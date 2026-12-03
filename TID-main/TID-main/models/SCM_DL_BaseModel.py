import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Concatenate, Dense, Dropout, Input
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam, SGD


class SCM_DL_Base:
    """Split-Combine-Merge Deep Learning (SCM-DL) 3-dal mimarisi."""

    def __init__(
        self,
        layer_units,
        activations,
        input_dim,
        output_dim,
        Optmzr='adam',
        Lossf='sparse_categorical_crossentropy',
        epochs=200,
        batch_size=32,
        validation_split=0.1,
        learning_rate=0.001,
        deepname='SCM_DL_Base',
        verbose=0,
    ):
        if input_dim < 3:
            raise ValueError("SCM_DL_Base 3 paralel dal kullandığı için input_dim >= 3 olmalıdır.")
        self.layer_units = layer_units
        self.activations = activations
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.Optmzr = Optmzr
        self.Lossf = Lossf
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.validation_split = float(validation_split)
        self.learning_rate = float(learning_rate)
        self.deepname = deepname
        self.verbose = verbose
        self.model = None

    def _split_three(self, X: np.ndarray) -> list[np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float32)
        size_crop = self.input_dim // 3
        x1 = X_arr[:, :size_crop]
        x2 = X_arr[:, size_crop : 2 * size_crop]
        x3 = X_arr[:, 2 * size_crop :]
        return [x1, x2, x3]

    def build_model(self):
        inputs = []
        outputs = []
        n_branches = len(self.layer_units)

        for modelnum in range(n_branches):
            if modelnum == n_branches - 1:
                size_crop = self.input_dim - ((n_branches - 1) * (self.input_dim // 3))
            else:
                size_crop = self.input_dim // 3

            branch_in = Input(shape=(size_crop,), name=f"branch_{modelnum}_in")
            tempmodel = Sequential(
                [
                    Input(shape=(size_crop,)),
                    Dense(self.layer_units[modelnum][0], activation=self.activations[modelnum][0]),
                    Dropout(0.3),
                    Dense(self.layer_units[modelnum][1], activation=self.activations[modelnum][1]),
                    Dropout(0.3),
                    Dense(self.layer_units[modelnum][2], activation=self.activations[modelnum][2]),
                    Dropout(0.3),
                ],
                name=f"scm_branch_{modelnum}",
            )
            inputs.append(branch_in)
            outputs.append(tempmodel(branch_in))

        concat_0_1 = Concatenate()([outputs[0], outputs[1]])
        concat_0_2 = Concatenate()([outputs[0], outputs[2]])
        concat_1_2 = Concatenate()([outputs[1], outputs[2]])

        x1 = Dense(128, activation='sigmoid')(concat_0_1)
        x2 = Dense(128, activation='sigmoid')(concat_0_2)
        x3 = Dense(128, activation='sigmoid')(concat_1_2)

        concat_output = Concatenate()([x1, x2, x3])
        x = Dense(128, activation='relu')(concat_output)
        final_output = Dense(self.output_dim, activation='softmax')(x)

        self.model = Model(inputs=inputs, outputs=final_output)

    def compile_model(self, optimizer, learning_rate, loss, metrics=['accuracy']):
        if isinstance(optimizer, str) and optimizer.lower() == 'sgd':
            opt = SGD(learning_rate=learning_rate)
        elif isinstance(optimizer, str) and optimizer.lower() == 'adam':
            opt = Adam(learning_rate=learning_rate if learning_rate >= 1e-4 else 1e-3)
        else:
            opt = optimizer

        loss_fn = (
            SparseCategoricalCrossentropy()
            if isinstance(loss, str) and loss.lower() == 'sparse_categorical_crossentropy'
            else loss
        )
        self.model.compile(optimizer=opt, loss=loss_fn, metrics=metrics)

    def summary(self):
        if self.model is not None:
            self.model.summary()

    def train(self, X_train, y_train, epochs=None, batch_size=None, validation_split=None):
        ep = self.epochs if epochs is None else int(epochs)
        bs = self.batch_size if batch_size is None else int(batch_size)
        splits = self._split_three(X_train)
        y_arr = np.asarray(y_train, dtype=np.int32)
        return self.model.fit(splits, y_arr, epochs=ep, batch_size=bs, verbose=self.verbose)

    def evaluate(self, X_test, y_test):
        splits = self._split_three(X_test)
        y_arr = np.asarray(y_test, dtype=np.int32)
        return self.model.evaluate(splits, y_arr, verbose=0)

    def predict(self, X_new_data):
        splits = self._split_three(X_new_data)
        return self.model.predict(splits, verbose=0)


class ShallowDL:
    def __init__(
        self,
        layer_units,
        activations,
        input_dim,
        output_dim,
        Optmzr='adam',
        Lossf='sparse_categorical_crossentropy',
        epochs=100,
        batch_size=32,
        validation_split=0.1,
        learning_rate=0.001,
        deepname='ShallowDL',
        verbose=0,
    ):
        self.layer_units = layer_units
        self.activations = activations
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.Optmzr = Optmzr
        self.Lossf = Lossf
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.validation_split = float(validation_split)
        self.learning_rate = float(learning_rate)
        self.deepname = deepname
        self.verbose = verbose
        self.model = None

    def build_model(self):
        layers = [Input(shape=(self.input_dim,))]
        for i in range(len(self.layer_units)):
            layers.append(Dense(units=self.layer_units[i], activation=self.activations[i]))
            if i > 0:
                layers.append(Dropout(0.3))
        layers.append(Dense(units=self.output_dim, activation='softmax'))
        self.model = Sequential(layers)

    def compile_model(self, optimizer, learning_rate, loss, metrics=['accuracy']):
        if isinstance(optimizer, str) and optimizer.lower() == 'sgd':
            opt = SGD(learning_rate=learning_rate)
        elif isinstance(optimizer, str) and optimizer.lower() == 'adam':
            opt = Adam(learning_rate=learning_rate if learning_rate >= 1e-4 else 1e-3)
        else:
            opt = optimizer
        loss_fn = (
            SparseCategoricalCrossentropy()
            if isinstance(loss, str) and loss.lower() == 'sparse_categorical_crossentropy'
            else loss
        )
        self.model.compile(optimizer=opt, loss=loss_fn, metrics=metrics)

    def train(self, X_train, y_train, epochs=None, batch_size=None, validation_split=None):
        ep = self.epochs if epochs is None else int(epochs)
        bs = self.batch_size if batch_size is None else int(batch_size)
        vs = self.validation_split if validation_split is None else float(validation_split)
        return self.model.fit(
            np.asarray(X_train, dtype=np.float32),
            np.asarray(y_train, dtype=np.int32),
            epochs=ep,
            batch_size=bs,
            validation_split=vs,
            verbose=self.verbose,
        )

    def evaluate(self, X_test, y_test):
        return self.model.evaluate(
            np.asarray(X_test, dtype=np.float32),
            np.asarray(y_test, dtype=np.int32),
            verbose=0,
        )

    def predict(self, X_new_data):
        return self.model.predict(np.asarray(X_new_data, dtype=np.float32), verbose=0)

    def summary(self):
        if self.model is not None:
            self.model.summary()
