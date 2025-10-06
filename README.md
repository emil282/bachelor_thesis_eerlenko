# Bachelor Thesis
### Assessment of the Clay Foundation Model for Automated Detection of Tropical Deforestation

**Author:** Emil Erlenkötter  
**Supervisor:** Jonas Hurst, Dr. Christian Knoth  
**University:** University of Münster  
**Year:** 2025

My bachelor thesis "Assessment of the Clay Foundation Model for automated detection of tropical deforestation" evaluates the Clay Foundation Model (v1.5) for automated detection of tropical deforestation in Rondônia, Brazil. Sentinel-2 data from 2022 and 2024 were processed into embeddings, and deforestation was identified using difference embeddings and Random Forest classification. The results show that Clay enables reliable detection of deforestation with high accuracy and low training data requirements.

## Setup

### Clay Foundation Model
To run the workflow independently, the Clay Foundation Model (version **v1.5**) must be downloaded in a first step.  
The model is available on Hugging Face:  
[https://huggingface.co/made-with-clay/Clay/tree/main](https://huggingface.co/made-with-clay/Clay/tree/main)

After downloading, place the checkpoint file (e.g. `clay-v1.5.ckpt`) into the following folder of this repository:  
`scripts\gen_emb\checkpoints`

### Clay Source Code
To run the embedding generation, the official Clay source code is required.  
It can be obtained from the Clay GitHub repository:  
[https://github.com/Clay-foundation/model](https://github.com/Clay-foundation/model)

After downloading or cloning the repository, copy its contents into the following folder of this project:  
`scripts\gen_emb\model`

### Conda Environment
The Conda environment specification for this project is provided in:  
`environment.yml`

## Repository Structure

- `scripts/pre_processing/` – scripts for preprocessing Sentinel-2 data, creating GeoTIFF composites for a specific AOI, and generating `.npz` tiles  
- `scripts/gen_emb/` – embedding generation workflow, needs integration of Clay 
- `scripts/tools/` – script for calculating difference embeddings
- `scripts/analysis/` – scripts for the Random Forest classification of difference embeddings used in the results section of the thesis
- `data/` – placeholder folder with generated datasets that can be used to test specific steps of the workflow  
- `environment.yml` – Conda environment specification  

## Additional Data

The Sentinel-2 median composites (June 2022 and June 2024), which serve as input data for this thesis,  
are provided externally due to file size. The files are available in GeoTIFF (.tif) format, were created in Google Earth Engine (GEE),  
and correspond to the study area in Rondônia, Brazil.  

They can be accessed via Sciebo:
- [Geotiffs](https://uni-muenster.sciebo.de/s/D7miLJLpDijYoyk)

In addition, the Sentinel-2 tile datasets (2022 and 2024) are provided externally.  
These consist of the extracted `.npz` tiles (each 2.56 km × 2.56 km) that were generated from the Sentinel-2 median composites.  
They serve as the direct input for the Clay Foundation Model embedding workflow.  

They can be accessed via Sciebo:  
- [Tiles 2022](https://uni-muenster.sciebo.de/s/r3wMejpJAp6pk6W)  
- [Tiles 2024](https://uni-muenster.sciebo.de/s/a99cbHAsRCEAP6X)




