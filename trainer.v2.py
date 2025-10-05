# Step 1: Import necessary libraries
print(" Importing libraries...")
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
print(" Libraries imported successfully")

# Step 2: Load the dataset
print("\n Loading Iris dataset...")
iris = load_iris()
X, y = iris.data, iris.target
print(f"   - Input data shape (X): {X.shape}")
print(f"   - Labels shape (y): {y.shape}")
print(f"   - Feature names: {iris.feature_names}")
print(f"   - Class names: {iris.target_names}")
print(f"   - Class distribution: {[sum(y == i) for i in range(3)]}")

# Step 3: Split into training (80%) and test (20%) sets
print("\n Splitting data into training and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"   - Training data: {X_train.shape[0]} samples")
print(f"   - Test data: {X_test.shape[0]} samples")
print(f"   - Class distribution in training: {[sum(y_train == i) for i in range(3)]}")
print(f"   - Class distribution in test: {[sum(y_test == i) for i in range(3)]}")

# Step 4: Scale the data to improve training
print("\n Normalizing the data...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"   - Normalized training data. Shape: {X_train_scaled.shape}")
print(f"   - Normalized test data. Shape: {X_test_scaled.shape}")
print(f"   - Training mean before normalization: {X_train.mean(axis=0)}")
print(f"   - Training mean after normalization: {X_train_scaled.mean(axis=0)}")
print(f"   - Training standard deviation after normalization: {X_train_scaled.std(axis=0)}")

# Step 5: Define the neural network
print("\n Building the neural network...")
# Two hidden layers with 10 and 5 neurons
mlp = MLPClassifier(
    hidden_layer_sizes=(10, 5),
    max_iter=1000,
    activation='relu',
    solver='adam',
    random_state=42
)
print("   - Architecture: 4 inputs → 10 neurons (ReLU) → 5 neurons (ReLU) → 3 outputs")
print("   - Maximum iterations: 1000")
print("   - Activation function: ReLU")
print("   - Solver: Adam")
print("   - Random seed: 42")

# Step 6: Train the model with backpropagation
print("\n Starting training...")
print("   - Training with backpropagation...")
mlp.fit(X_train_scaled, y_train)
print(" Training completed!")
print(f"   - Iterations performed: {mlp.n_iter_}")
print(f"   - Final loss: {mlp.loss_:.4f}")

# Step 7: Evaluate the model on the test set
print("\n Evaluating the model with test data...")
y_pred = mlp.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"   - Test data accuracy: {accuracy:.4f}")
print(f"\n Model accuracy: {accuracy:.2%}")