import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# Lectura de datos
df = pd.read_csv('datos_vigas_test08.csv')

X = df[['L_m', 'b_m', 'h_m', 'E_Pa', 'P_N']].to_numpy()
y = df['delta_mm'].to_numpy()
groups = df['beam_id'].to_numpy()

# Separacion de datos por viga
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7)
idx_train, idx_test = next(gss.split(X, y, groups))

X_train, X_test = X[idx_train], X[idx_test]
y_train, y_test = y[idx_train], y[idx_test]

# Escalamiento utilizando solo entrenamiento
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Identificacion de vigas
ids_train = set(groups[idx_train])
ids_test = set(groups[idx_test])
interseccion = ids_train & ids_test

# Comprobacion automatica
assert len(interseccion) == 0, "Existe fuga entre grupos"
assert np.allclose(scaler.mean_, X[idx_train].mean(axis=0))

# Resultados
print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Vigas train:", sorted(ids_train))
print("Vigas test:", sorted(ids_test))
print("Vigas compartidas:", len(interseccion))
print("Pruebas superadas correctamente")
