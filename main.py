import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
 
 ##   load the iris dataset
dataset = load_iris()

#### Display basic information about the dataset
print("Dataset Overview")

print("Measurement columns :", dataset.feature_names)

# Display the flower species names
print("Species labels :", list(dataset.target_names))
print("Total samples :", len(dataset.data))

preview_df = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

preview_df["species"] = [
    dataset.target_names[t]
    for t in dataset.target
]

print("── First 5 Rows ──")

print(preview_df.head(), "\n")
measurements = dataset.data
species      = dataset.target 

## Split into Training & Test Sets


measurements_train, measurements_test, species_train, species_test = train_test_split(
    measurements,
    species,
    test_size=0.2,    
    random_state=42
)

# Display the number of samples
print(f"Training Samples : {len(measurements_train)}")
print(f"Testing Samples  : {len(measurements_test)}")

# BUILD THE KNN CLASSIFIER

 ## Create the KNN model
knn = KNeighborsClassifier(n_neighbors=3)

## Train the model using training data
knn.fit(measurements_train, species_train)
print("\n--- Training Complete ---")
print(f"KNN Model Successfully Trained (k = 3)")

#### EVALUATE THE MODEL

##### Predict flower species using test data
predictions = knn.predict(measurements_test)

accuracy = accuracy_score(species_test, predictions)
print(f"Test Accuracy : {accuracy * 100:.1f}%")

#### Predict a Single Unknown Sample
### sepal_len, sepal_wid, petal_len, petal_wid
unknown_sample = [[5.1, 3.5, 1.4, 0.2]]
predicted_index   = knn.predict(unknown_sample)[0]
predicted_species = dataset.target_names[predicted_index]

print("── Prediction for Unknown Sample ──")
print(f"  Measurements : {unknown_sample[0]}")
print(f"  Predicted    : {predicted_species}")