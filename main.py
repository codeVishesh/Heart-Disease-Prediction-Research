# # from src.preprocess import load_and_preprocess_data
# # from src.simulate_longitudinal import simulate_longitudinal_data
# # from src.model import build_lstm_model
# # from src.train import train_model
# # from src.evaluate import evaluate_model

# # X, y = load_and_preprocess_data("data/framingham.csv")
# # X_seq = simulate_longitudinal_data(X, timesteps=5)

# # model = build_lstm_model((X_seq.shape[1], X_seq.shape[2]))
# # model, X_test, y_test = train_model(model, X_seq, y)
# # evaluate_model(model, X_test, y_test)


# from src.preprocess import load_and_preprocess_data
# from src.simulate_longitudinal import simulate_longitudinal_data
# from src.model import build_lstm_model
# from src.train import train_model
# from src.evaluate import evaluate_model

# # Load data
# X, y = load_and_preprocess_data("data/framingham.csv")

# # Simulate longitudinal sequences
# X_seq = simulate_longitudinal_data(X, timesteps=5)

# # Build model
# model = build_lstm_model(
#     input_shape=(X_seq.shape[1], X_seq.shape[2])
# )

# # Train with class weights
# model, X_test, y_test = train_model(model, X_seq, y)

# # Evaluate with lower threshold (better recall)
# evaluate_model(model, X_test, y_test, threshold=0.3)


from src.preprocess import load_and_preprocess_data
from src.simulate_longitudinal import simulate_longitudinal_data
from src.model import build_lstm_model
from src.train import train_model
from src.evaluate import evaluate_model

# Load & preprocess data
X, y = load_and_preprocess_data("data/framingham.csv")

# Generate longitudinal sequences
X_seq = simulate_longitudinal_data(X, timesteps=5)

# Build model
model = build_lstm_model(
    input_shape=(X_seq.shape[1], X_seq.shape[2])
)

# Train model
model, X_test, y_test = train_model(model, X_seq, y)

# Evaluate with optimal threshold
evaluate_model(model, X_test, y_test)
