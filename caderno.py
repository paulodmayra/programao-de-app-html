# Importar bibliotecas
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Gerar dataset sintético
np.random.seed(42)
num_samples = 300

engine_size = np.random.uniform(1.0, 5.0, num_samples)  # litros
weight = np.random.uniform(1500, 4000, num_samples)     # libras
horsepower = np.random.uniform(70, 300, num_samples)    # hp
age = np.random.randint(0, 20, num_samples)             # anos

# Preço (target) com ruído
price = (
    20000
    + engine_size * 3500
    + weight * 3.5
    + horsepower * 120
    - age * 800
    + np.random.normal(0, 2000, num_samples)
)

# Criar DataFrame
df = pd.DataFrame({
    'engine_size': engine_size,
    'weight': weight,
    'horsepower': horsepower,
    'age': age,
    'price': price
})

# Visualizar dados
df.head()

# Preparar dados para treino
X = df[['engine_size', 'weight', 'horsepower', 'age']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Treinar modelo de regressão linear
model = LinearRegression()
model.fit(X_train, y_train)

# Previsões
y_pred = model.predict(X_test)

# Avaliar modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'MSE: {mse:.2f}')
print(f'R²: {r2:.3f}')

# Visualizar resultados
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Preço Real')
plt.ylabel('Preço Previsto')
plt.title('Preço Real vs Previsto')
plt.show()
