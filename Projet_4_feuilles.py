import tensorflow as tf
import keras 
from keras import layers
import matplotlib.pyplot as plt
import numpy as np

b=32
chemin="" #écrire ici le chemin vers votre dossier Leaf 2 (ou Leaf selon le nombre d'images que vous voulez utiliser)
entrainement = keras.utils.image_dataset_from_directory(
    chemin,
    labels="inferred",
    label_mode="categorical",
    image_size=(175,175),
    batch_size=b,
    shuffle=True,
    seed=42,
    validation_split=0.2,
    subset="training",
)

validation = keras.utils.image_dataset_from_directory(
    chemin,
    labels="inferred",
    label_mode="categorical",
    image_size=(175,175),
    batch_size=b,
    shuffle=True,
    seed=42,
    validation_split=0.2,
    subset="validation",
)
class_names=entrainement.class_names

#normalisation des vecteurs

normalisation=keras.layers.Rescaling(1./255)

entrainement=entrainement.map(lambda x,y:(normalisation(x),y))
validation=validation.map(lambda x,y:(normalisation(x),y))


model = keras.Sequential(
    [
        layers.Conv2D(
            filters=10,
            kernel_size=(4,4),
            strides=(1,1),
            padding='valid',
            activation="relu",
            input_shape=(175,175,3)),
        layers.MaxPooling2D(
            pool_size=(2,2)),
        layers.Flatten(),
        layers.Dense(4, activation="softmax")#determine la probabilité de chaque neuronne
    ]
)
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=['accuracy']
)
#Entrainement
model.fit(
    entrainement,
    epochs=20,
    validation_data=validation,
    verbose="auto",
)


eval =model.evaluate(validation)
print("Loss: ",eval[0])
print("Precision: ",eval[1])

imagetest="" #écrire le chemin vers une image que vous voulez tester 

#chargement et traitement de l'image de test

img=keras.utils.load_img(imagetest, target_size=(175,175))
img_array = keras.utils.img_to_array(img)
img_array=img_array/255.0
img_array=np.expand_dims(img_array,axis=0)


#Prédiction
predict=model.predict(img_array)
classe_predict=np.argmax(predict[0])
confiance = predict[0][classe_predict]

print(f"Classe prédite: {class_names[classe_predict]}")
print(f"Confiance: {confiance *100:.1f}%")
print(f"Probabilité des autres classes: { {class_names[i]: f'{predict[0][i]*100:.1f}%' for i in range(4)} }")


plt.imshow(keras.utils.load_img(imagetest))
plt.title(f"Prédit: {class_names[classe_predict]} ({confiance*100:.1f}%)")

plt.show()
