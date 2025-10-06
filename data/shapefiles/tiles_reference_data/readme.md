# tiles_deforestation.map

This shapefile represents the self-created reference dataset used in the thesis.  
It contains the spatial layout of all tiles, their IDs, and assigned labels.  

- **Column `deforest`**: encodes the deforestation label  
  - `1` = deforestation  
  - `0` = no deforestation  

- **Column `split`**: defines the data split for the Random Forest workflow  
  - `Train` = tiles used for training  
  - `Valid` = tiles used for validation  
  - `Bad` = tiles with NaN values (excluded from analysis)  

The shapefile thus provides both the spatial arrangement of tiles and the corresponding classification/partitioning information.  
It forms the **reference dataset for evaluating deforestation detection** in this work.

