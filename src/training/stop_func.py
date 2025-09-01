from tensorflow.keras.callbacks import Callback

class CustomEarlyStopping(Callback):
    """
    Early stopp training by checking loss value improvement on validation data (from 5 last epochs).
    """
    def __init__(self, monitor='val_loss', patience=5, min_delta=0.01):
        super(CustomEarlyStopping, self).__init__()
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.best = float('inf')
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        current = logs.get(self.monitor)
        if current is None:
            return

        if current < self.best - self.min_delta:
            self.best = current
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(f"Stopping early at epoch {epoch + 1}")
                self.model.stop_training = True