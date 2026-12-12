import numpy as np
import torch

from torch import nn

from sklearn.base import (
    BaseEstimator,
    ClassifierMixin
)

from sklearn.pipeline import Pipeline

from sklearn.utils.validation import (
    check_X_y,
    check_array,
    check_is_fitted
)

from .models import build_selected_preprocessor


# ==================== NEURAL NETWORK ARCHITECTURE ====================

class HotelMLP(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_layers=(128, 64, 32),
        dropout=0.0
    ):

        super().__init__()

        layers = []

        previous_size = input_size

        for hidden_size in hidden_layers:

            layers.append(
                nn.Linear(
                    previous_size,
                    hidden_size
                )
            )

            layers.append(
                nn.ReLU()
            )

            if dropout > 0:

                layers.append(
                    nn.Dropout(dropout)
                )

            previous_size = hidden_size

        # Binary classification output.
        # BCEWithLogitsLoss handles sigmoid internally.

        layers.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(
            *layers
        )

    def forward(self, X):

        return self.network(X).squeeze(-1)


# ==================== SKLEARN COMPATIBLE CLASSIFIER ====================

class TorchMLPClassifier(
    ClassifierMixin,
    BaseEstimator
):

    def __init__(
        self,
        hidden_layers=(128, 64, 32),
        learning_rate=0.001,
        weight_decay=0.0001,
        batch_size=512,
        epochs=50,
        dropout=0.0,
        class_weight=None,
        device="cuda",
        random_state=42,
        verbose=True
    ):

        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.dropout = dropout
        self.class_weight = class_weight
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    # ==================== TRAINING ====================

    def fit(self, X, y):

        X, y = check_X_y(
            X,
            y,
            dtype=np.float32
        )

        self.classes_ = np.unique(y)

        if not np.array_equal(
            self.classes_,
            [0, 1]
        ):

            raise ValueError(
                "Expected binary target containing 0 and 1."
            )

        self.n_features_in_ = X.shape[1]

        torch.manual_seed(
            self.random_state
        )

        if self.device == "cuda":

            if not torch.cuda.is_available():

                raise RuntimeError(
                    "CUDA is not available."
                )

            torch.cuda.manual_seed_all(
                self.random_state
            )

        device = torch.device(
            self.device
        )

        # ==================== TRANSFER DATA ====================

        X_tensor = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=device
        )

        y_tensor = torch.as_tensor(
            y,
            dtype=torch.float32,
            device=device
        )

        # ==================== BUILD MODEL ====================

        self.model_ = HotelMLP(

            input_size=self.n_features_in_,

            hidden_layers=self.hidden_layers,

            dropout=self.dropout

        ).to(device)

        # ==================== CLASS BALANCING ====================

        if self.class_weight == "balanced":

            negative_count = int(
                np.sum(y == 0)
            )

            positive_count = int(
                np.sum(y == 1)
            )

            self.pos_weight_ = (
                negative_count / positive_count
            )

            pos_weight = torch.tensor(

                self.pos_weight_,

                dtype=torch.float32,

                device=device
            )

            criterion = nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )

        elif self.class_weight is None:

            self.pos_weight_ = 1.0

            criterion = nn.BCEWithLogitsLoss()

        else:

            raise ValueError(
                "Unsupported class_weight."
            )

        # ==================== OPTIMIZER ====================

        optimizer = torch.optim.AdamW(

            self.model_.parameters(),

            lr=self.learning_rate,

            weight_decay=self.weight_decay
        )

        self.loss_history_ = []

        sample_count = len(X_tensor)

        if self.verbose:

            print(
                f"\nTraining Neural Network on {device}"
            )

            print(
                f"Training samples: {sample_count}"
            )

            print(
                f"Transformed features: "
                f"{self.n_features_in_}"
            )

            print(
                f"Positive class weight: "
                f"{self.pos_weight_:.4f}"
            )

        # ==================== TRAINING LOOP ====================

        for epoch in range(self.epochs):

            self.model_.train()

            indices = torch.randperm(
                sample_count,
                device=device
            )

            epoch_loss = torch.zeros(
                (),
                device=device
            )

            for start in range(

                0,

                sample_count,

                self.batch_size

            ):

                batch_indices = indices[
                    start:start + self.batch_size
                ]

                X_batch = X_tensor[
                    batch_indices
                ]

                y_batch = y_tensor[
                    batch_indices
                ]

                optimizer.zero_grad(
                    set_to_none=True
                )

                logits = self.model_(
                    X_batch
                )

                loss = criterion(
                    logits,
                    y_batch
                )

                loss.backward()

                optimizer.step()

                epoch_loss += (
                    loss.detach() * len(batch_indices)
                )

            average_loss = (

                epoch_loss.item()

                / sample_count
            )

            if not np.isfinite(
                average_loss
            ):

                raise ValueError(
                    "Non-finite training loss detected."
                )

            self.loss_history_.append(
                average_loss
            )

            if self.verbose and (

                (epoch + 1) % 10 == 0

                or epoch == 0

                or epoch + 1 == self.epochs

            ):

                print(

                    f"Epoch {epoch + 1:>3}/{self.epochs} | "

                    f"Loss: {average_loss:.6f}",

                    flush=True
                )

        # Ensure GPU computation is complete.

        if device.type == "cuda":

            torch.cuda.synchronize(device)

        # Store the fitted model on CPU for portability
        # and future model serialization.

        self.model_ = self.model_.cpu()

        self.model_.eval()

        return self

    # ==================== PROBABILITY PREDICTION ====================

    def predict_proba(self, X):

        check_is_fitted(
            self,
            "model_"
        )

        X = check_array(
            X,
            dtype=np.float32
        )

        if X.shape[1] != self.n_features_in_:

            raise ValueError(
                "Incorrect number of input features."
            )

        X_tensor = torch.as_tensor(
            X,
            dtype=torch.float32
        )

        probabilities = []

        self.model_.eval()

        with torch.inference_mode():

            for start in range(
                0,
                len(X_tensor),
                4096
            ):

                batch = X_tensor[
                    start:start + 4096
                ]

                logits = self.model_(
                    batch
                )

                positive_probs = torch.sigmoid(
                    logits
                )

                probabilities.append(
                    positive_probs.numpy()
                )

        positive_probs = np.concatenate(
            probabilities
        )

        negative_probs = (
            1.0 - positive_probs
        )

        return np.column_stack([

            negative_probs,

            positive_probs
        ])

    # ==================== CLASS PREDICTION ====================

    def predict(self, X):

        probabilities = self.predict_proba(
            X
        )

        return (

            probabilities[:, 1] >= 0.5

        ).astype(int)


# ==================== BASELINE BUILDER ====================

def build_nn(
    selected_features=None,
    class_weight=None,
    hidden_layers=(128, 64, 32),
    learning_rate=0.001,
    weight_decay=0.0001,
    batch_size=512,
    epochs=50,
    dropout=0.0,
    device="cuda",
    verbose=True
):

    preprocessor = build_selected_preprocessor(
        selected_features
    )

    model = TorchMLPClassifier(

        hidden_layers=hidden_layers,

        learning_rate=learning_rate,

        weight_decay=weight_decay,

        batch_size=batch_size,

        epochs=epochs,

        dropout=dropout,

        class_weight=class_weight,

        device=device,

        random_state=42,

        verbose=verbose
    )

    return Pipeline([

        ("preprocessor", preprocessor),

        ("classifier", model)

    ])