# Classification-de-feuilles-CNN
Moteur de classification d'images de feuilles via un réseau de neuronnes convolutif  (Keras/Tensorflow)

Présentation du projet :

Ce projet consiste à concevoir un modèle de classification d’images capable d’identifier différentes espèces de plantes à partir d’images de feuilles au format jpg. 

Fonctionnalités : 

-Pipeline de données : Chargement automatisé et normalisation des images au format 175x175
-Architecture CNN : Implémentation d’un réseau de neurones convolutifs (Conv2D, MaxPooling) pour l’extraction de caractéristiques spatiales.
-Evaluation et Métriques : Suivi de la précision et de la valeur de Loss sur un dataset de validation (20% du dataset)

Résultats techniques :

Le modèle utilisé l’optimiseur Adam et une fonction de perte Categorical CrossEntropy.
-Nombre de classes : 4
-Format des données d’entrée : 175x175 jpg.
-Précision : le modèle renvoie la classe prédite accompagnée d’un pourcentage de probabilité, permettant de juger de la fiabilité du diagnostic.

Configuration :

Note importante : Pour l’entraînement des données, vous devez posséder un dossier d’images structuré par classes. Modifiez la variable du chemin dans le script :
chemin = “votre/chemin/vers/le/dossier”

De même pour :

imagetest=”votre/chemin/vers/votre/image.jpg”

Installation et Utilisation :

Cloner le repo 
Installer les dépendances (bibliothèques pythons nécessaires) via votre terminal : pip install tensorflow matplotlib numpy
Lancer l’entraînement et l’inférence: python Projet_4_feuilles.py à partir des images du dossier Leaf 2 (base de donnée restreinte) 


