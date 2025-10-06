# Random Forest Experiments

This folder contains scripts used to train, evaluate, and visualize Random Forest classifiers on the difference embeddings.  
The experiments incrementally added training tiles in balanced steps of 10 (5 per class) and evaluated performance after each step.  
From these results, learning curves and error analyses for the classification tasks *Deforestation* vs. *Stable Forest* were derived.

## split_embeddings_train_val.py
Splits the full set of Sentinel-2 difference embeddings (~1310 tiles) into a 70% training set and a 30% validation set.  
Embeddings containing NaN values are excluded.

## random_forest_classifier.py
Main script to train the Random Forest classifier on the difference embeddings.  
Training proceeds in balanced increments of 5 tiles per class, with evaluation on the validation set after each step.  
Metrics include Accuracy, Precision, Recall, and F1-Score.

## random_forest_precision_recall_curve.py
Generates precision-recall curves from the classifier results, allowing a detailed view of the trade-off between sensitivity and specificity.

## random_forest_precision_recall_tiles.py
Outputs the IDs of false positives and false negatives for further spatial analysis.  
These IDs were mapped back to the study area in ArcGIS to analyze misclassified tiles.

## generate_precision_recall_plot.py
Utility script to produce final plots of the precision-recall results and learning curves for integration into the thesis.
