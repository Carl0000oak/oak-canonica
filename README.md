# oak

Implementacao em Python da transformacao OAK estruturada por quantis,
com cascata equivariante de escalas, piso relativo e aproximacao inversa.

## Instalacao direto do GitHub

pip install "oak-transform @ git+https://github.com/Carl0000oak/oak-canonica.git"

## Exemplo de uso

import numpy as np
from oak import OAK

x = np.array([1.0, 2.0, 3.0, 5.0, 12.0])
modelo = OAK(f="raiz4", c=0.10).fit(x)
y = modelo.transform(x)
x_rec = modelo.inverse(y)
