# Receptive Field

Région spatiale de l'image d'entrée qui influence l'activation de ce neurone.

$$
r_l = r_{l-1} + (k_l - 1) \cdot j_{l-1}
$$

* $k_l$ : kernel size
* $j_{l-1} = \prod_{i=1}^{l-1} s_i$, avec $s_i$ : stride

**Effectif vs Théorique** (2 différences) :
* Les pixels n'ont pas le même poids.
* Propager une image random, créer un tenseur de gradient vide sauf au centre spatial où on met $1 \rightarrow$ passe backward $\rightarrow$ carte d'influence de chaque pixel.

# Métriques REFINED-BIAS

$$
\text{Shape-Sens} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{r_{\text{shape}, i}}
$$

* $N$ : Nb d'échantillons
* $r_{\text{shape}, i}$ : rang de la forme correcte pour le $i$-ème échantillon

$$
\text{Texture-Sens} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{r_{\text{texture}, i}}
$$

$$
\text{Texture-Preference} = \frac{\text{Texture-Sens}}{\text{Texture-Sens} + \text{Shape-Sens}}
$$

$$
\text{Shape-Preference} = \frac{\text{Shape-Sens}}{\text{Texture-Sens} + \text{Shape-Sens}}
$$

## MRR vs Top-1

* Une petite erreur a moins de poids : pour finir 2ème $\rightarrow 0.5$ vs $0.0$.

## Bagnet

Les **bagnets** sont des réseaux de convolution où on force pour avoir un petit champs recepteur.
bagnet33 à donc un receptive field théorique de 33x33 pixels.
Il a été montré comme fortement biaisé par la texture (ce qui est cohérent avec ce qu'on veut prouver)

