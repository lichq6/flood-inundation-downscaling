/********************************************************************************************
 * @file    downscaling_inundation.c
 * @brief   Offline spatial downscaling of flood inundation from coarse routed runoff to a
 *          high-resolution inundation-depth map.
 *
 *          This is a NON-hydrodynamic downscaler. Given a coarse-resolution (hundreds of
 *          metres to ~1 km) gridded runoff / water-volume field produced by a large-scale
 *          distributed hydrological model, it redistributes that water onto a high-resolution
 *          DEM under a water-balance constraint. Each fine grid cell iteratively transfers
 *          water to its lowest neighbour (lowest absolute water level = DEM elevation +
 *          storage) until the basin-wide average water-surface gradient falls below a
 *          threshold, so that water converges into low-lying areas. The result is a
 *          fine-resolution inundation-depth map, without solving the Saint-Venant equations,
 *          which keeps runtime and memory/disk usage low over large domains.
 *
 * @input   dynamic : Routed_YYYYMMDDHH.bin (coarse routed runoff, unit mm, any domain mask)
 *          static  : (1) high-resolution DEM binary file whose mask is inside the routed mask
 *                    (2, optional) land-cover binary file with the same mask as the DEM
 * @output  Inundation_YYYYMMDD00.tif (fine-resolution inundation depth, unit m, GeoTIFF
 *          float32, NoData = -9999, mask equal to the DEM mask)
 *
 * @author  Chaoqun Li
 * @version 1.2
 * @date    2025-02
 *
 * Version history:
 *   2022.08  v0.5  Weitian Chen  Original algorithm prototype / concept design (C++)
 *   2024.05  v1.0  Chaoqun Li   Integrated as an offline-packaged, self-adaptive algorithm
 *                               driven by a txt control file
 *   2024.10  v1.1  Chaoqun Li   Added OpenMP parallel computation
 *   2025.02  v1.2  Chaoqun Li   Added Python array sharing to bypass the difficulty of
 *                               calling GDAL directly from C; enables direct GDAL output and
 *                               saves disk space
 *
 * Build (requires Python3.x dev headers + GDAL/NumPy for the embedded Python, and OpenMP):
 *   gcc -g3 downscaling_inundation.c -o Inundation.exe \
 *       -I$CONDA_PREFIX/include/python3.9 -lpython3.9 -L$CONDA_PREFIX/lib -lm -fopenmp
 *
 * Usage:
 *   ./Inundation.exe config_InunDownscale.txt
 **********************************************************************************************/


#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#include <limits.h>
#include <assert.h>
#include "omp.h"

#define PYOBJ PyObject*
#define NoData -9999 
#define MAXSTRING 1024 
#define TRUE 1 
#define LEAPYR(y) (!((y)%400) || (!((y)%4) && ((y)%100)))




/* Grid cell: one fine-resolution pixel carrying all the state used by the downscaling scheme. */
typedef struct
{
	double Storage;               /* Water storage / inundation depth of this cell (m) */
	double Dem;                   /* Ground elevation from the high-resolution DEM (m) */
	double Runout;                /* Water transferred out of this cell in one iteration (m) */
	double Runin;                 /* Water transferred into this cell in one iteration (m) */
	double Absolute_h;            /* Absolute water level = Dem + Storage (m) */
	int to_inundate_index_row;    /* Row of the cell this water flows toward (legacy) */
	int to_inundate_index_col;    /* Col of the cell this water flows toward (legacy) */
	int row_in_routed;            /* Row index of the corresponding coarse routed cell */
	int col_in_routed;            /* Col index of the corresponding coarse routed cell */
	char   flag_isDepression;     /* 1 if this cell is a local depression (holds water, no outflow) */
	char   noData;                /* 1 if this cell lies outside the valid DEM mask */
	float  grad;                  /* Currently unused; placeholder for a local gradient */
	unsigned char landcover;      /* Land-cover class (used only when land cover is enabled) */
}Hydro_cell;


/* ---- Forward declarations (full Doxygen docs are at each function definition) ---- */
void readLayer(char *filename, float **buffer,int row, int col);                       /* read a float raster from a raw binary file */
void readLayer_ubyte(char *filename, unsigned char **buffer,int row, int col);         /* read an unsigned-char raster from a raw binary file */
void writeLayer(char *filename, float  **buffer,int row, int col);                     /* (unused) write a float raster to a raw binary file */
void *calloc2d(size_t row, size_t col, size_t size);                                   /* allocate a 2-D array as an array of row pointers */
void free2d(void *ptr);                                                                /* free a 2-D array allocated by calloc2d */
void inundating_balance_Grad(Hydro_cell **Grid,int *rows_valid_dem,int *cols_valid_dem, int total_valid_pixels_dem); /* core iterative downscaling */
void get_control_param(char *filename);                                                /* parse the txt control file into global parameters */
int get_max_inun_depth_daily(float **buffer_2d_float,float **routed_2d_float,int yy,int mm,int dd); /* daily max routed runoff over all time steps */
void GetNextTime(int timeStep, int *current_Minitue,int *current_Hour,int *current_Day,int *current_Month, int *current_Year); /* advance the calendar clock */
/**********************************************************
   					GLOBAL PARAMETER
***********************************************************/
char   file_dem[128];
char   file_dem_tif[128];
char   file_landcover[128];
char   path_in[128];
char   path_out[128];

int    Num_Threds=2;
int    model_time_step=3; // hours
int    OUTPUT_TXT = 0;
int    IF_LAND_COVER = 1;

float GRAD_THRESHOLD=0.01;
int   max_loop_tme=120;

// GeoMask info
int   Row_Routed = 720; 		
int   Col_Routed = 870;
float ll_Lon_Routed = 107.25;
float ll_Lat_Routed = 24.5;
float resolution_Routed = 1.f/120.f;
int   Row_Dem = 2184; 		
int   Col_Dem = 3287;
float ll_Lon_Dem = 111.8909;
float ll_Lat_Dem = 27.8823;
float resolution_Dem = 1.f/3600.f;

float dem_valid_threshold=0.0; // default

int y1_,y2,m1,m2,d1,d2;
int minitue=0;

/**********************************************************
   						MAIN ROUTINE
***********************************************************/

/**
 * Entry point. Reads the control file, allocates all grids, drives the daily downscaling loop,
 * and (via the embedded Python/GDAL) writes the resulting inundation-depth GeoTIFFs.
 *
 * @param argc argument count (expects the control-file path as the single argument)
 * @param argv argument vector
 * @return 0 on success
 */
int main(int argc, char *argv[])
{
	
	int    yy,mm,dd,hh,i,j;
	int    m,n;
	int    num;
	int    dt=3;
	size_t size;
	int    s = 0;
	char   Cord_char[64];
	char   filename_in[1024];
	char   filename_out[1024];
	char   instr[1024];
	FILE   *pfile;
	int    file_bExist=0;
	
	float lat=0.f;
	float lon=0.f;
	float storage=0.f;
	
	int total_valid_pixels_dem=0;
    
    // Get global param
	get_control_param(argv[1]);
	float lat_top_routed = ll_Lat_Routed + Row_Routed*resolution_Routed;
	float lat_top_Dem = ll_Lat_Dem + Row_Dem*resolution_Dem;	
	Hydro_cell **Grid;
	float      **buffer_2d_float;
	float      **routed_2d_float;
	float      **dem_2d;
	unsigned char **landcover_2d;
	int        *rows_valid_dem;
	int        *cols_valid_dem;
	 
	Grid   = (Hydro_cell **)calloc2d(Row_Dem,Col_Dem, sizeof(Hydro_cell));
	dem_2d = (float **)calloc2d(Row_Dem,Col_Dem, sizeof(float));
	buffer_2d_float=(float **)calloc2d(Row_Routed,Col_Routed, sizeof(float));
	routed_2d_float=(float **)calloc2d(Row_Routed,Col_Routed, sizeof(float));
	
	if (IF_LAND_COVER)
	{
		landcover_2d = (unsigned char **)calloc2d(Row_Dem,Col_Dem, sizeof(unsigned char));
		readLayer_ubyte(file_landcover, landcover_2d,Row_Dem,Col_Dem);
	}
		
	//  load dem array
	readLayer(file_dem, dem_2d,Row_Dem,Col_Dem);
	
	for(m=1;m<Row_Dem-1;m++)
	for(n=1;n<Col_Dem-1;n++)
	{
		if(dem_2d[m][n]>=0.)
		  total_valid_pixels_dem++;
	}
	printf("\nTotal valid DEM pixels: %d\n\n",total_valid_pixels_dem);
	rows_valid_dem = (int *)malloc(total_valid_pixels_dem*sizeof(int));
	cols_valid_dem = (int *)malloc(total_valid_pixels_dem*sizeof(int));
	
	
	/**************************************************************************************************************/
	//                         PYTHON
	/**************************************************************************************************************/
    
	int rows,cols;
    double left=0.,top=0.,right=0.,btm=0.,res=0.;	
    float **p_2d_fl=NULL;
    float *p_raw=NULL;
    size_t siez_float;  	
	// Initialize the Python interpreter
    Py_Initialize();
    Py_buffer view_arr_2d;
    
    PYOBJ pArgs=NULL;
    PYOBJ Obj_GdalDriver = NULL;
    PYOBJ tmp = NULL;
    PYOBJ Obj_GdalOutband  = NULL;
	// Import the required Python modules    
    PYOBJ pModule_Gdal = PyImport_ImportModule("osgeo.gdal");
    PYOBJ pModule_GdalArray = PyImport_ImportModule("osgeo.gdal_array");
    PYOBJ pModule_Numpy = PyImport_ImportModule("numpy");
    if ( pModule_Gdal != NULL && pModule_GdalArray != NULL  && pModule_Numpy != NULL )
        printf("\n *** Python Module imported! ***\n\n");    
    else{
        printf("Module importing failure.....\n");
        exit(-1);
    }
	// Get the basic spatial info of the raster data
    PYOBJ Obj_GdalFunction = PyObject_GetAttrString(pModule_Gdal, "Open");    
    PYOBJ Obj_GdalDataset = PyObject_CallOneArg(Obj_GdalFunction,PyUnicode_DecodeFSDefault(file_dem_tif));// Call the Python function
    if (Obj_GdalDataset != NULL) 
    {
        // Process the return value from the Python function
        printf("Spatial info of the GeoTIFF file:\n\n");
        cols=(int)PyLong_AsLong(PyObject_GetAttrString(Obj_GdalDataset, "RasterXSize"));
        rows=(int)PyLong_AsLong(PyObject_GetAttrString(Obj_GdalDataset, "RasterYSize"));
        printf("** Rows : %d\n** Cols : %d\n", rows,cols);
        
        PYOBJ GeoTiffInfo = PyObject_CallMethod(Obj_GdalDataset, "GetGeoTransform",NULL);
        if(PyTuple_CheckExact(GeoTiffInfo))
        {
            left=PyFloat_AsDouble(PyTuple_GetItem(GeoTiffInfo,0));
            top=PyFloat_AsDouble(PyTuple_GetItem(GeoTiffInfo,3));
            res=PyFloat_AsDouble(PyTuple_GetItem(GeoTiffInfo,1));
            btm=top-rows*res;
            right=left+cols*res;
            printf("** Resolution : %.10lf deg\n",res);
            printf("** left :\t%.10lf\n** right :\t%.10lf\n** top :\t%.10lf\n** bottom:\t%.10lf\n\n",left,right,top,btm);
        }
        else
            printf("Failure! Can't get geo-info of TIFF file!\n\n"); 
	}
    else {
    	printf("Cannot get GeoInfo of the TIFF file.\n\n");
    	exit(-1);
	}
        
    // Get the 2-D raster array    
    Obj_GdalFunction = PyObject_GetAttrString(pModule_GdalArray, "LoadFile");
    PYOBJ Obj_NumpyArr2d = PyObject_CallOneArg(Obj_GdalFunction,PyUnicode_DecodeFSDefault(file_dem_tif));
    if(Obj_NumpyArr2d== NULL)
    {
    	printf("Cannot load TIFF file 2-D array.\n");
    	exit(-1);
	}
    if(PyObject_GetBuffer(Obj_NumpyArr2d, &view_arr_2d, PyBUF_WRITABLE)<0) // C takes over the 2-D array from Python (zero-copy shared buffer) 
    {
        printf("C Failure of get GeoTFF numpy 2d-array from Python memory!\n");
        PyBuffer_Release(&view_arr_2d); 
        exit(-1);
    }
	if(!PyBuffer_IsContiguous(&view_arr_2d,(char)'C')){
		printf("2D data array in memory is Fortran style, not C\n");
		exit(-1);
	}
    
    // Point the C 2-D row-pointer array at the shared buffer 
    p_raw=(float*)(view_arr_2d.buf);
    p_2d_fl=calloc(rows, sizeof(float*));
    siez_float=sizeof(float);
    for(i=0;i<rows;i++)
       p_2d_fl[i]=&(p_raw[i*cols]);
	/**************************************************************************************************************/
	// Done: read TIFF and obtain array + geo-parameter info from Python 
	/**************************************************************************************************************/     
	

	int pixels_num=0;
	
	/*******************   Initialize   *******************/  
	for(m=0;m<Row_Dem;m++)
	for(n=0;n<Col_Dem;n++)
	{ 	
		 
		Grid[m][n].to_inundate_index_row=-1;
		Grid[m][n].to_inundate_index_col=-1;
		Grid[m][n].Runin=0.;
		Grid[m][n].Runout=0.;
		Grid[m][n].flag_isDepression=0;
		Grid[m][n].grad=0.;
		
		if(dem_2d[m][n]>=dem_valid_threshold)
		{	
			if(m!=0 && m!=(Row_Dem-1) && n!=0 && n!=(Col_Dem-1))
			{
				Grid[m][n].noData=0;
				Grid[m][n].Storage=0.; 
				
				rows_valid_dem[pixels_num]=m;
				cols_valid_dem[pixels_num]=n;
				
				Grid[m][n].Dem=(double)dem_2d[m][n];
				Grid[m][n].Absolute_h=Grid[m][n].Dem;	
			
				// Row and Col in routed file
				lat=lat_top_Dem-(0.5+m)*resolution_Dem;
				lon=ll_Lon_Dem+(0.5+n)*resolution_Dem;
				Grid[m][n].row_in_routed=(int)((lat_top_routed-lat)/resolution_Routed);
				Grid[m][n].col_in_routed=(int)((lon-ll_Lon_Routed)/resolution_Routed);
					
				pixels_num++;				
			}
		}
		else
		{
			Grid[m][n].noData=1;
			Grid[m][n].Storage=-9999.; 
			Grid[m][n].Dem=-9999.;
			Grid[m][n].Absolute_h=-9999.;
			Grid[m][n].row_in_routed=-1;
			Grid[m][n].col_in_routed=-1;
		}
	}
	printf("Initialization completed!\n\n");
	printf("Now downscale the flood inundation map !\n\n");
	/*******************Load routed array which is derived by DRIVE.***********************/
	
	// Daily loop from start day to end day
	yy=y1_; mm=m1; dd=d1; hh=0;
	while(yy!=y2 || mm!=m2 || dd!=d2)
	{
		printf("**** DAY : %4d-%02d-%02d ****\n\n",yy,mm,dd);
		// get max inundation depth of all the steps of today
		file_bExist = get_max_inun_depth_daily(buffer_2d_float,routed_2d_float,yy,mm,dd);
		if(file_bExist==0)
		{
			GetNextTime(1440,&minitue, &hh, &dd, &mm, &yy);	
			printf("**** SKIP THIS DAY ****\n\n");
			continue;
		}
		
		for(i=0;i<total_valid_pixels_dem;i++)
		{
			m=rows_valid_dem[i];
			n=cols_valid_dem[i];
			Grid[m][n].Storage=routed_2d_float[Grid[m][n].row_in_routed][Grid[m][n].col_in_routed]/1000.; // mm->m
			Grid[m][n].Absolute_h=Grid[m][n].Storage+Grid[m][n].Dem;
	    }		
		/*******************Downscaling***********************/    
    	inundating_balance_Grad(Grid,rows_valid_dem,cols_valid_dem, total_valid_pixels_dem);
		


	
	    // output TIF	
		for(m=0;m<Row_Dem;m++)
		for(n=0;n<Col_Dem;n++) 
		{
			p_2d_fl[m][n]=(float)Grid[m][n].Storage;
		}	

		memset(filename_out,0,1024);
		strcat(filename_out,path_out); //
		sprintf(Cord_char,"Inundation_%4d%02d%02d00.tif",yy,mm,dd);
		strcat(filename_out,Cord_char);
		
	/**************************************************************************************************************/
	// Write the output TIFF
	/**************************************************************************************************************/  
    // Prepare arguments for writing the TIFF 
    pArgs = PyTuple_New(6);
    PyTuple_SetItem(pArgs, 0, Py_BuildValue("s", filename_out));
    PyTuple_SetItem(pArgs, 1, Py_BuildValue("i", cols));
    PyTuple_SetItem(pArgs, 2, Py_BuildValue("i", rows));
    PyTuple_SetItem(pArgs, 3, Py_BuildValue("i", 1));
    PyTuple_SetItem(pArgs, 4, Py_BuildValue("i", 6)); // float32 data type (GDT_Float32 = 6) 
    PyTuple_SetItem(pArgs, 5, Py_BuildValue("[s]","COMPRESS=LZW")); // Important: optional keyword args to Python functions must be passed as a list 
    
    
    Obj_GdalFunction     = PyObject_GetAttrString(pModule_Gdal, "GetDriverByName");
    Obj_GdalDriver = PyObject_CallOneArg(Obj_GdalFunction,PyUnicode_DecodeFSDefault("GTiff"));
    
	Obj_GdalDataset        =  PyObject_CallMethod(Obj_GdalDriver,"Create","O",pArgs);
	tmp              =  PyObject_CallMethod(Obj_GdalDataset,"SetGeoTransform","[d,d,d,d,d,d]",left,res,0.,top,0.,-res);
    Obj_GdalOutband  =  PyObject_CallMethod(Obj_GdalDataset,"GetRasterBand","i",1);
    tmp 				   =  PyObject_CallMethod(Obj_GdalOutband,"SetNoDataValue","d",-9999.0);
    tmp					   =  PyObject_CallMethod(Obj_GdalOutband,"WriteArray","O",Obj_NumpyArr2d);
    tmp					   =  PyObject_CallMethod(Obj_GdalDataset,"FlushCache",NULL);
    if(Obj_GdalDataset!=NULL)
		printf("File %s generated!\n\n",filename_out);		
		
		
		GetNextTime(1440,&minitue, &hh, &dd, &mm, &yy);	
	}
	printf("**************************************\n");
	printf("*End of flood inundation downscaling!*\n");
	printf("**************************************\n");
	

	if(IF_LAND_COVER)
		free2d(landcover_2d);
	
	free2d(dem_2d);
	free2d(Grid);
	free2d(buffer_2d_float);
	free2d(routed_2d_float);
	free(rows_valid_dem);
	free(cols_valid_dem);
	
	
	Py_DECREF(pModule_Gdal);
	Py_DECREF(pModule_GdalArray);
	Py_DECREF(pModule_Numpy);
	Py_DECREF(Obj_GdalFunction);
	Py_DECREF(Obj_GdalDataset);
	Py_DECREF(Obj_NumpyArr2d);
	Py_DECREF(pArgs);
	Py_DECREF(Obj_GdalDriver);
	Py_DECREF(tmp);
    Py_DECREF(Obj_GdalOutband);
    // FREE MEMORY
    PyBuffer_Release(&view_arr_2d);   
	
	
    for(i=0;i<rows;i++)
       p_2d_fl[i]=NULL;
    free(p_2d_fl);	
    Py_Finalize();	
	
	
	
 return 0;
}

/**
 * Read a float raster from a raw binary file (row-major, float32), one row at a time.
 *
 * @param filename path to the binary file
 * @param buffer   pre-allocated 2-D array of `row` pointers, each holding `col` floats
 * @param row      number of rows
 * @param col      number of columns
 */
void readLayer(char *filename, float **buffer,int row, int col)
{
  int i,j;
  FILE *pfile;
  size_t size;  

  if((pfile=fopen(filename, "rb"))==NULL)
  {
    printf("Cann't open the data file: %s \n", filename);
    exit(-1);
  }
  
  for(i=0;i<row;i++)
  {
    size=fread(buffer[i],sizeof(float),col,pfile);
    
    
  }
  fclose(pfile);

  return;
}

/**
 * Read an unsigned-char raster from a raw binary file (row-major, uint8), one row at a time.
 *
 * @param filename path to the binary file
 * @param buffer   pre-allocated 2-D array of `row` pointers, each holding `col` bytes
 * @param row      number of rows
 * @param col      number of columns
 */
void readLayer_ubyte(char *filename, unsigned char **buffer,int row, int col)
{
  int i,j;
  FILE *pfile;
  size_t size;  

  if((pfile=fopen(filename, "rb"))==NULL)
  {
    printf("Cann't open the data file: %s \n", filename);
    exit(-1);
  }

  for(i=0;i<row;i++)
  {
    size=fread(buffer[i],sizeof(unsigned char),col,pfile);
  }
  fclose(pfile);
	
}

/**
 * Allocate a 2-D array as an array of `row` pointers, each pointing to a zeroed block of
 * `col * size` bytes. An extra trailing NULL pointer is stored so that free2d() knows where to
 * stop. NOTE: this is NOT one contiguous block - each row is a separate allocation.
 *
 * @param row  number of rows
 * @param col  number of columns (elements) per row
 * @param size size in bytes of one element
 * @return pointer to the row-pointer array, or NULL on allocation failure
 */
void *calloc2d(size_t row, size_t col, size_t size)
{
	void **arry;
	int i = 0;

	/* add an extra element to the array of pointers */
	arry = calloc(row+1, sizeof(size));
	if(arry == NULL)
	{
	  printf("can't allocate memory!\n");
		return arry;
	}
	
	for(i=0; i<row; i++)
	{
		arry[i]=calloc(col, size);
		if(arry[i]==NULL)
		{
			arry[i] = 0;
			free2d(arry);
			printf("can't allocate memory!\n");			
			return NULL;
		}
	}
	/* set the last(extra) element to 0 so free2d knows to stop */
	arry[row]=0;
	return arry;
}

/**
 * Free a 2-D array allocated by calloc2d(). Iterates over the row pointers until it hits the
 * trailing NULL sentinel, frees each row, then frees the pointer array itself.
 *
 * @param ptr pointer returned by calloc2d()
 */
void free2d(void *ptr)
{
	void **arry;
	int i=0;
	arry = ptr;
	/* will stop on ary[i]==0, which was set in [cm]alloc2d */
	while(arry[i++])
	{
		free(arry[i-1]); 
	}
	free(ptr);
}

/**
 * Core downscaling step: iteratively redistribute the stored water over the fine grid.
 *
 * In each loop iteration every valid cell recomputes its absolute water level
 * (Absolute_h = Dem + Storage), then searches its 3x3 neighbourhood for the neighbour with
 * the lowest absolute water level. A cell whose own level is the local minimum is marked as
 * a depression (flag_isDepression = 1) and releases no water; every other cell transfers
 * half of the level difference (capped by its own storage) to that lowest neighbour. After
 * one pass the storage is updated as Storage += Runin - Runout. The iteration stops when the
 * basin-wide average water-surface gradient drops below GRAD_THRESHOLD or max_loop_tme is
 * reached.
 *
 * @param Grid                    fine grid (Row_Dem x Col_Dem) of Hydro_cell
 * @param rows_valid_dem          row indices of all valid DEM cells (flattened)
 * @param cols_valid_dem          col indices of all valid DEM cells (flattened)
 * @param total_valid_pixels_dem  number of valid DEM cells
 */
void inundating_balance_Grad(Hydro_cell **Grid,int *rows_valid_dem,int *cols_valid_dem, int total_valid_pixels_dem)
{

	int i, j, m, n;
	int ii, jj;
	float Grad,tmp_grad;
	float grad_total;
	float lenth;
	int loop_count = 0;
	int num_list;

	while (TRUE)
	{
		Grad = 0.f;
		tmp_grad=0.f;
		num_list = 0;
		
		double min_abs_h = 0.; 
		int min_abs_index_row = 0;
		int min_abs_index_col = 0;
		
        clock_t start, finish;
        start = clock();
       
		for (i = 0; i < total_valid_pixels_dem; i++)
		{
			m=rows_valid_dem[i];
			n=cols_valid_dem[i];
			
			Grid[m][n].flag_isDepression = 0;// Reset flag to 0; a value of 1 marks this cell as a local depression (no outflow)
			Grid[m][n].Runin = 0.0;// Reset Runin
			Grid[m][n].Runout = 0.0;

			Grid[m][n].Absolute_h = Grid[m][n].Dem + Grid[m][n].Storage;
		}
				
		/* Parallel loop over all valid cells. Each thread processes a subset of the flattened
		 * valid-cell list. Grad and num_list are shared and updated atomically; every other loop
		 * local is private. */
		#pragma omp parallel for num_threads(Num_Threds) shared(Grad,num_list) private(tmp_grad,i,j,min_abs_h,\
			                     min_abs_index_row,min_abs_index_col,lenth,ii,jj)
		for (m = 0; m<total_valid_pixels_dem; m++)
		{
			i=rows_valid_dem[m];
			j=cols_valid_dem[m];

			if (Grid[i][j].Storage < 0)
			{
				printf("Pixel [%05d,%05d] storage < 0 (%f), check it!\n",i,j,Grid[i][j].Storage);
				continue;
			}
			
			min_abs_h = Grid[i][j].Absolute_h; //initialize minimum 
			min_abs_index_row = i;
			min_abs_index_col = j;
			
			for (ii = i - 1; ii < i + 2; ii++)
			for (jj = j - 1; jj < j + 2; jj++)
			{
				if (Grid[ii][jj].noData == 1)
					continue;
				if (Grid[ii][jj].Absolute_h < min_abs_h)
				{
					min_abs_h = Grid[ii][jj].Absolute_h;
					min_abs_index_row = ii;
					min_abs_index_col = jj;
				}
			}

			// If the cell itself is the local minimum, mark it as a depression
			if (min_abs_index_row == i && min_abs_index_col == j)
			{
				Grid[i][j].flag_isDepression = 1;
			}

			// For non-depression cells, compute Runout toward the lowest neighbor
			if (Grid[i][j].flag_isDepression == 0)
			{
				Grid[i][j].Runout = (Grid[i][j].Absolute_h - Grid[min_abs_index_row][min_abs_index_col].Absolute_h) / 2;
				if (Grid[i][j].Runout > Grid[i][j].Storage)
				{
					Grid[i][j].Runout = Grid[i][j].Storage;
				}
				/* WARNING: potential data race here. Multiple threads may add to the same
				 * neighbour's Runin at once (an unsynchronized read-modify-write), which can
				 * lose updates. This needs an atomic update or a per-thread reduction buffer
				 * to be correct under OpenMP. */
				Grid[min_abs_index_row][min_abs_index_col].Runin += Grid[i][j].Runout;
				
				if(Grid[i][j].Storage > 1e-6)
				{
					if (abs(min_abs_index_row+ min_abs_index_col - i - j) == 1)
						lenth = 12.5;
					else
						lenth = 12.5 * 1.414;
					
					tmp_grad=(Grid[i][j].Absolute_h - Grid[min_abs_index_row][min_abs_index_col].Absolute_h)/lenth;
					#pragma omp atomic
					Grad += tmp_grad;
					#pragma omp atomic
					num_list++;

				}
			}

		} //for (m = 0; m<total_valid_pixels_dem; m++)
		#pragma omp barrier
		
		finish = clock();
		
		// Update every pixel's water storage
		for (m = 0; m<total_valid_pixels_dem; m++)
		{
			i=rows_valid_dem[m];
			j=cols_valid_dem[m];
			Grid[i][j].Storage = Grid[i][j].Storage + Grid[i][j].Runin - Grid[i][j].Runout;// NOTE: precipitation is not accounted for here
			if (Grid[i][j].Storage < 0)
				printf("Pixel [%05d,%05d] storage < 0 (%f), DEN=%.2lf, check it!\n",i,j,Grid[i][j].Storage,Grid[i][j].Dem);
		}
		grad_total = Grad/num_list;
		loop_count++;
		printf("Loop %02d || Average gradient : %.6f\n",loop_count,grad_total);
		
		if (grad_total < GRAD_THRESHOLD)
		{
			printf("**** Finished. Global average gradient: %.6f ****\n",grad_total);
			break;
		}
		
		if (loop_count >= max_loop_tme)
			break;

	}	// while (TRUE)
	
	return;
}

/**
 * Write a float raster to a raw binary file (row-major, float32).
 *
 * NOTE: this helper is currently unused - the program writes GeoTIFF output via Python/GDAL
 * instead. Kept for a potential future switch back to binary output.
 *
 * @param filename path to the binary file
 * @param buffer   2-D array of `row` pointers, each holding `col` floats
 * @param row      number of rows
 * @param col      number of columns
 */
void writeLayer(char *filename, float **buffer,int row, int col)
{
   int i,j;
   FILE *pfile;
   size_t size;

  // output binary  
   if((pfile=fopen(filename, "wb"))==NULL)
   {
      printf("Cann't open the data file: %s \n", filename);
      exit(-1);
   }

   for(i=0;i<row;i++)
   for(j=0;j<col;j++)
    {
      size=fwrite(&buffer[i][j],sizeof(float),1,pfile);
    }
    fclose(pfile);
  return;
}
/**
 * Parse the txt control file and populate the global parameters (paths, grid geometry, time
 * range, thresholds, thread count, etc.). Lines beginning with '#' or blank lines are skipped.
 *
 * @param filename path to the control file
 */
void get_control_param(char *filename)
{
   FILE *gp;
   char cmdstr[1024];
   char optstr[1024];

   if((gp=fopen(filename, "r"))==NULL)
   {
      printf("Cann't open the control file: %s \n", filename);
      exit(-1);
   }
   
   int line=0;
   
   fgets(cmdstr,MAXSTRING,gp);
   while(!feof(gp)) 
	{
		line++;
    if(cmdstr[0]!='#' && cmdstr[0]!='\n' && cmdstr[0]!='\0') {

      sscanf(cmdstr,"%s",optstr);
      
      /*************************************
       Get Model Global Parameters
      *************************************/
      
      if(strcasecmp("Num_Threds",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&Num_Threds);
      }
      
      else if(strcasecmp("FILE_DEM_BIN",optstr)==0) {
        sscanf(cmdstr,"%*s %s",file_dem);
      } 
     
      else if(strcasecmp("FILE_DEM_TIF",optstr)==0) {
        sscanf(cmdstr,"%*s %s",file_dem_tif);
      } 

      else if(strcasecmp("FILE_LANDCOVER_BIN",optstr)==0) {
        sscanf(cmdstr,"%*s %s",file_landcover);
        if(strcasecmp("None",file_landcover)==0) IF_LAND_COVER=0;
        else IF_LAND_COVER=1;
      } 
      
      else if(strcasecmp("PATH_MODEL_RESULT",optstr)==0) {
        sscanf(cmdstr,"%*s %s",path_in);
      } 

      else if(strcasecmp("PATH_OUTPUT",optstr)==0) {
        sscanf(cmdstr,"%*s %s",path_out);
      } 
      
      else if(strcasecmp("MODEL_TIME_STEP",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&model_time_step);
      }

      else if(strcasecmp("OUTPUT_TXT",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&OUTPUT_TXT);
      }
      
      else if(strcasecmp("GRAD_THRESHOLD",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&GRAD_THRESHOLD);
      }
      
      else if(strcasecmp("Row_Routed",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&Row_Routed);
      }
      
      else if(strcasecmp("Col_Routed",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&Col_Routed);
      }
      
      else if(strcasecmp("ll_Lon_Routed",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&ll_Lon_Routed);
      }
      
      else if(strcasecmp("ll_Lat_Routed",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&ll_Lat_Routed);
      }
      
      else if(strcasecmp("resolution_Routed",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&resolution_Routed);
      }

      else if(strcasecmp("Row_Dem",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&Row_Dem);
      }
      
      else if(strcasecmp("Col_Dem",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&Col_Dem);
      }
      
      else if(strcasecmp("ll_Lon_Dem",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&ll_Lon_Dem);
      }
      
      else if(strcasecmp("ll_Lat_Dem",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&ll_Lat_Dem);
      }
      
      else if(strcasecmp("resolution_Dem",optstr)==0) {
        sscanf(cmdstr,"%*s %f",&resolution_Dem);
      }
      
      else if(strcasecmp("START_YEAR",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&y1_);
      }
      
      else if(strcasecmp("START_MONTH",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&m1);
      }
      
      else if(strcasecmp("START_DAY",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&d1);
      }
      
      else if(strcasecmp("END_YEAR",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&y2);
      }
      
      else if(strcasecmp("END_MONTH",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&m2);
      }
      
      else if(strcasecmp("END_DAY",optstr)==0) {
        sscanf(cmdstr,"%*s %d",&d2);
      }
      
	  /***********************************
        Unrecognized Global Parameter Flag
        ***********************************/
      else
	       printf("WARNING: Unrecognized option in the global parameter file:\n %s is unknown - check your spelling\n", optstr);
	       
      
    } //if(cmdstr[0]!='#' && cmdstr[0]!='\n' && cmdstr[0]!='\0')
      
	fgets(cmdstr,MAXSTRING,gp);
	}
	
	return;     	
}

/**
 * Load all routed-runoff time steps of one day and compute the per-cell MAXIMUM runoff across
 * those steps (not a sum). Steps per day = 24 / model_time_step. Returns 0 (and the caller
 * skips the day) if the first file of the day is missing.
 *
 * @param buffer_2d_float  scratch buffer reused for each single time step (Row_Routed x Col_Routed)
 * @param routed_2d_float  output: element-wise daily maximum (Row_Routed x Col_Routed)
 * @param y                year of the day to load
 * @param m                month of the day to load
 * @param d                day of month to load
 * @return 1 on success, 0 if the day's data is missing
 */
int get_max_inun_depth_daily(float **buffer_2d_float,float **routed_2d_float,int y,int m,int d)
{
	char   Cord_char[64];
	char   filename[1024];
	char   instr[1024];
	FILE   *pfile;
	
	int ii,jj,step;
	
	int steps_per_daily = 24/model_time_step;
	if(steps_per_daily<1 || steps_per_daily>24)
	{
		printf("model steps per days is error. Check it!\n\n");
		exit(-1);
	}
	
	int yy=y;
	int dd=d;
	int mm=m;
	int hh=0;
	int minute=0;
	
	for(ii=0;ii<Row_Routed;ii++)
	{
		memset(routed_2d_float[ii],0,Col_Routed*sizeof(float));
	}
	
	for(step=0;step<steps_per_daily;step++)
	{
		memset(filename,0,1024);
		strcat(filename,path_in); // /home/chaoqun.li/
		sprintf(Cord_char,"Routed_%4d%02d%02d%02d.bin",yy,mm,dd,hh);
		strcat(filename,Cord_char);

		pfile = fopen(filename, "rb");
		{
			if(pfile==NULL)
			{
				printf("*** ERROR! *** File %s doesn't exist. Check it!\n",filename);
				return 0;
			}
		}
		fclose(pfile);
		readLayer(filename,buffer_2d_float,Row_Routed,Col_Routed);  // Routed_YYYYMMDDHH.bin
		
		for(ii=0;ii<Row_Routed;ii++)
		for(jj=0;jj<Col_Routed;jj++)
		{
			if(buffer_2d_float[ii][jj]>routed_2d_float[ii][jj])
				routed_2d_float[ii][jj]=buffer_2d_float[ii][jj];
		}
		GetNextTime(model_time_step*60,&minitue, &hh, &dd, &mm, &yy);
	}
	
	
	return 1;	
}

/**
 * Advance the calendar clock by `timeStep` minutes, handling minute/hour/day/month/year
 * rollover (including leap years). Updates the five output parameters in place.
 *
 * @param timeStep         minutes to advance (0..N)
 * @param current_Minitue  pointer to the current minute
 * @param current_Hour     pointer to the current hour
 * @param current_Day      pointer to the current day of month
 * @param current_Month    pointer to the current month
 * @param current_Year     pointer to the current year
 */
void GetNextTime(int timeStep, int *current_Minitue,int *current_Hour,
       int *current_Day,int *current_Month, int *current_Year)
{
  int monthDay[13] ={0,31, 28, 31, 30, 31, 30, 31,31, 30,31, 30,31};
  int Minitue=*current_Minitue;
  int Hour=*current_Hour;
  int Day=*current_Day;
  int Month=*current_Month;
  int Year=*current_Year;
  int leap=0;
 
  if(((Year%400)==0)||((Year%4==0)&&(Year%100!=0)))
     leap =1;
  if(leap==1)
    monthDay[2]=29;


  /*****Get the current time elements ***************/
  if(timeStep<60) //the file name includes the minitues
  {
    Minitue=Minitue + timeStep;
    if(Minitue>=60)
    {
      Minitue=Minitue - 60;
      Hour++;
    }
  }
 
  if(timeStep>=60) 
    Hour= Hour + timeStep/60;
  
  if(Hour>=24)
  {
    Day++;
    Hour=Hour-24;
  }
  if(Day>monthDay[Month])
  {
    Day= Day - monthDay[Month];
    Month++;
  }
  if(Month>12)
  {
    Month=1;
    Year++;
  }   

  *current_Minitue=Minitue;
  *current_Hour=Hour;
  *current_Day=Day;
  *current_Month=Month;
  *current_Year=Year;

  return; 
}

