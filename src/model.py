# # # # from tensorflow.keras.models import Sequential
# # # # from tensorflow.keras.layers import LSTM, Dense, Dropout

# # # # def build_lstm_model(input_shape):
# # # #     model = Sequential([
# # # #         LSTM(64, input_shape=input_shape),
# # # #         Dropout(0.3),
# # # #         Dense(32, activation="relu"),
# # # #         Dense(1, activation="sigmoid")
# # # #     ])
# # # #     model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# # # #     return model

# # # from tensorflow.keras.models import Sequential
# # # from tensorflow.keras.layers import LSTM, Dense, Dropout
# # # from tensorflow.keras.metrics import Recall, AUC

# # # def build_lstm_model(input_shape):
# # #     model = Sequential([
# # #         LSTM(64, input_shape=input_shape),
# # #         Dropout(0.3),
# # #         Dense(32, activation="relu"),
# # #         Dense(1, activation="sigmoid")
# # #     ])

# # #     model.compile(
# # #         optimizer="adam",
# # #         loss="binary_crossentropy",
# # #         metrics=[
# # #             "accuracy",
# # #             Recall(name="recall"),
# # #             AUC(name="auc")
# # #         ]
# # #     )

# # #     return model

# # from tensorflow.keras.models import Sequential
# # from tensorflow.keras.layers import LSTM, Dense, Dropout
# # from tensorflow.keras.metrics import Recall, AUC

# # def build_lstm_model(input_shape):
# #     model = Sequential([
# #         LSTM(64, input_shape=input_shape),
# #         Dropout(0.3),
# #         Dense(32, activation="relu"),
# #         Dense(1, activation="sigmoid")
# #     ])

# #     model.compile(
# #         optimizer="adam",
# #         loss="binary_crossentropy",
# #         metrics=[
# #             Recall(name="recall"),
# #             AUC(name="auc")
# #         ]
# #     )

# #     return model


# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, Dense, Dropout
# from tensorflow.keras.metrics import Recall, AUC

# def focal_loss(gamma=2., alpha=0.75):
#     def loss(y_true, y_pred):
#         y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
#         return -tf.reduce_mean(
#             alpha * y_true * tf.pow(1 - y_pred, gamma) * tf.math.log(y_pred) +
#             (1 - alpha) * (1 - y_true) * tf.pow(y_pred, gamma) * tf.math.log(1 - y_pred)
#         )
#     return loss

# def build_lstm_model(input_shape):
#     model = Sequential([
#         LSTM(64, input_shape=input_shape),
#         Dropout(0.3),
#         Dense(32, activation="relu"),
#         Dense(1, activation="sigmoid")
#     ])

#     model.compile(
#         optimizer="adam",
#         loss=focal_loss(),
#         metrics=[Recall(name="recall"), AUC(name="auc")]
#     )

#     return model

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.metrics import Recall, AUC

def focal_loss(gamma=2.0, alpha=0.75):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        return -tf.reduce_mean(
            alpha * y_true * tf.pow(1 - y_pred, gamma) * tf.math.log(y_pred) +
            (1 - alpha) * (1 - y_true) * tf.pow(y_pred, gamma) * tf.math.log(1 - y_pred)
        )
    return loss

def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    # 👇 THIS IS WHERE YOU ADD THEM
    model.compile(
        optimizer="adam",
        loss=focal_loss(),
        metrics=[
            AUC(curve="PR", name="pr_auc"),   # Precision–Recall AUC
            AUC(name="roc_auc"),              # ROC-AUC
            Recall(name="recall")              # Sensitivity
        ]
    )

    return model
