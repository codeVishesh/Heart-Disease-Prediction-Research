# # # from sklearn.model_selection import train_test_split

# # # # from sklearn.utils.class_weight import compute_class_weight
# # # # import numpy as np

# # # def train_model(model, X, y):
# # #     X_train, X_test, y_train, y_test = train_test_split(
# # #         X, y, test_size=0.2, random_state=42
# # #     )
# # #     model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.2)
# # #     return model, X_test, y_test


# # # # def get_class_weights(y):
# # # #     classes = np.unique(y)
# # # #     weights = compute_class_weight(
# # # #         class_weight="balanced",
# # # #         classes=classes,
# # # #         y=y
# # # #     )
# # # #     return dict(zip(classes, weights))

# # from sklearn.model_selection import train_test_split
# # from sklearn.utils.class_weight import compute_class_weight
# # import numpy as np

# # def get_class_weights(y):
# #     classes = np.unique(y)
# #     weights = compute_class_weight(
# #         class_weight="balanced",
# #         classes=classes,
# #         y=y
# #     )
# #     return dict(zip(classes, weights))

# # def train_model(model, X, y):
# #     X_train, X_test, y_train, y_test = train_test_split(
# #         X, y, test_size=0.2, random_state=42, stratify=y
# #     )

# #     class_weights = get_class_weights(y_train)

# #     model.fit(
# #         X_train, y_train,
# #         epochs=30,
# #         batch_size=32,
# #         validation_split=0.2,
# #         class_weight=class_weights,
# #         verbose=1
# #     )

# #     return model, X_test, y_test


from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

def get_custom_class_weights():
    return {
        0: 1.0,   # healthy
        1: 3.0    # disease (controlled emphasis)
    }

def train_model(model, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    early_stop = EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        class_weight=get_custom_class_weights(),
        callbacks=[early_stop],
        verbose=1
    )

    return model, X_test, y_test


# from imblearn.over_sampling import SMOTE
# from sklearn.model_selection import train_test_split

# def train_model(model, X, y):
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )

#     # Flatten time-series for SMOTE
#     ns, ts, nf = X_train.shape
#     X_flat = X_train.reshape(ns, ts * nf)

#     smote = SMOTE(random_state=42)
#     X_res, y_res = smote.fit_resample(X_flat, y_train)

#     X_res = X_res.reshape(-1, ts, nf)

#     model.fit(
#         X_res, y_res,
#         epochs=40,
#         batch_size=32,
#         validation_split=0.2,
#         verbose=1
#     )

#     return model, X_test, y_test
