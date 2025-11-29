import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.models import Model

# paths
train_path = "train"
test_path = "test"
val_path = "val"

img = 224
batch = 16

# data generators
train_gen = ImageDataGenerator(
    rescale=1/255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

test_gen = ImageDataGenerator(rescale=1/255)

train_data = train_gen.flow_from_directory(
    train_path,
    target_size=(img, img),
    batch_size=batch,
    class_mode="binary"
)

val_data = test_gen.flow_from_directory(
    val_path,
    target_size=(img, img),
    batch_size=batch,
    class_mode="binary"
)

test_data = test_gen.flow_from_directory(
    test_path,
    target_size=(img, img),
    batch_size=batch,
    class_mode="binary"
)

# model
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(img, img, 3))
base.trainable = False  # freeze base model

x = Flatten()(base.output)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
out = Dense(1, activation="sigmoid")(x)

model = Model(base.input, out)

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# train model
model.fit(train_data, validation_data=val_data, epochs=5)

# evaluate
loss, acc = model.evaluate(test_data)
print("Test Accuracy:", acc)

# save model
model.save("pneumonia_model.h5")

print("Model saved as pneumonia_model.h5")
