import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')


class ProcesadorDatos:
    
    def __init__(self, filepath='shopping_behavior_updated.csv'):
        self.filepath = filepath
        self.df = None
        
    def load_data(self):
        self.df = pd.read_csv(self.filepath)
        
        np.random.seed(42)
        self.df['Month'] = np.random.randint(1, 13, size=len(self.df))
        self.df['Year'] = 2024
        
        self.clean_data()
        print(f"Dataset: {self.df.shape[0]} registros, {self.df['Item Purchased'].nunique()} productos")
        return self.df
    
    def clean_data(self):
        print("\n" + "="*80)
        print("LIMPIEZA DE DATOS")
        print("="*80)
        
        registros_iniciales = len(self.df)
        
        print("\n1. Normalizando cabeceras...")
        self.df.columns = self.df.columns.str.strip()
        columnas_originales = self.df.columns.tolist()
        print(f"   Columnas: {columnas_originales}")
        
        print("\n2. Verificando valores nulos/NA...")
        nulos_por_columna = self.df.isnull().sum()
        nulos_totales = nulos_por_columna.sum()
        
        if nulos_totales > 0:
            print(f"   Se encontraron {nulos_totales} valores nulos:")
            for col, count in nulos_por_columna[nulos_por_columna > 0].items():
                print(f"      - {col}: {count} nulos")
            
            self.df.dropna(inplace=True)
            print(f"   Filas con nulos eliminadas: {registros_iniciales - len(self.df)}")
        else:
            print(f"   No se encontraron valores nulos")
        
        print("\n3. Verificando valores vacios...")
        columnas_texto = self.df.select_dtypes(include=['object']).columns
        filas_vacias_eliminadas = 0
        
        for col in columnas_texto:
            self.df[col] = self.df[col].astype(str).str.strip()
            
            mask_vacios = (self.df[col] == '') | (self.df[col] == 'nan') | (self.df[col] == 'None')
            vacios_count = mask_vacios.sum()
            
            if vacios_count > 0:
                print(f"   {col}: {vacios_count} valores vacios encontrados")
                self.df = self.df[~mask_vacios]
                filas_vacias_eliminadas += vacios_count
        
        if filas_vacias_eliminadas > 0:
            print(f"   Total de filas con valores vacios eliminadas: {filas_vacias_eliminadas}")
        else:
            print(f"   No se encontraron valores vacios")
        
        print("\n4. Verificando duplicados...")
        duplicados_antes = self.df.duplicated().sum()
        
        if duplicados_antes > 0:
            print(f"   Se encontraron {duplicados_antes} registros duplicados")
            self.df.drop_duplicates(inplace=True)
            print(f"   Duplicados eliminados")
        else:
            print(f"   No se encontraron duplicados")
        
        print("\n5. Validando rangos de datos numericos...")
        
        if 'Age' in self.df.columns:
            edad_invalida = ((self.df['Age'] < 18) | (self.df['Age'] > 100)).sum()
            if edad_invalida > 0:
                print(f"   {edad_invalida} registros con edad invalida (<18 o >100)")
                self.df = self.df[(self.df['Age'] >= 18) & (self.df['Age'] <= 100)]
            else:
                print(f"   Edades validas (18-100 anos)")
        
        if 'Purchase Amount (USD)' in self.df.columns:
            montos_negativos = (self.df['Purchase Amount (USD)'] < 0).sum()
            if montos_negativos > 0:
                print(f"   {montos_negativos} registros con monto negativo")
                self.df = self.df[self.df['Purchase Amount (USD)'] >= 0]
            else:
                print(f"   Montos de compra validos (>=0)")
        
        if 'Review Rating' in self.df.columns:
            rating_invalido = ((self.df['Review Rating'] < 1) | (self.df['Review Rating'] > 5)).sum()
            if rating_invalido > 0:
                print(f"   {rating_invalido} registros con rating invalido")
                self.df = self.df[(self.df['Review Rating'] >= 1) & (self.df['Review Rating'] <= 5)]
            else:
                print(f"   Ratings validos (1-5)")
        
        self.df.reset_index(drop=True, inplace=True)
        
        registros_finales = len(self.df)
        registros_eliminados = registros_iniciales - registros_finales
        porcentaje_eliminado = (registros_eliminados / registros_iniciales) * 100
        
        print("\n" + "="*80)
        print("RESUMEN DE LIMPIEZA")
        print("="*80)
        print(f"Registros iniciales: {registros_iniciales}")
        print(f"Registros finales: {registros_finales}")
        print(f"Registros eliminados: {registros_eliminados} ({porcentaje_eliminado:.2f}%)")
        print("="*80)
    
    def Analisis_datos(self):
        return {
            'nulos': self.df.isnull().sum().sum(),
            'duplicados': self.df.duplicated().sum(),
            'registros': len(self.df),
            'productos': self.df['Item Purchased'].nunique()
        }
    
    def Preparacion_prediccion_ventas(self, lookback=3):
        sales_by_product_month = self.df.groupby(['Item Purchased', 'Month']).size().reset_index(name='Sales')
        sales_pivot = sales_by_product_month.pivot(
            index='Item Purchased', 
            columns='Month', 
            values='Sales'
        ).fillna(0)
        
        mejores_prod = sales_pivot.sum(axis=1).sort_values(ascending=False).head(10)
        return sales_pivot, mejores_prod
    
    def Productos_secuencia(self, sales_pivot, nombre_prod, lookback=3):
        product_sales = sales_pivot.loc[nombre_prod].values
        
        X, y = [], []
        for i in range(len(product_sales) - lookback):
            X.append(product_sales[i:i+lookback])
            y.append(product_sales[i+lookback])
        
        X = np.array(X)
        y = np.array(y)
        
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, X_test, y_train, y_test

class Algoritmo_Genetico:
    
    def __init__(self, X_train, y_train, X_val, y_val, task='classification', n_classes=4):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.task = task
        self.n_classes = n_classes
        self.input_dim = X_train.shape[1]
        
        self.param_ranges = {
            'hidden_layer_1': (32, 256),    # Neuronas en capa 1
            'hidden_layer_2': (16, 128),    # Neuronas en capa 2
            'hidden_layer_3': (8, 64),      # Neuronas en capa 3
            'dropout_rate': (0.1, 0.5),     # Dropout
            'learning_rate': (0.0001, 0.01), # Learning rate
            'batch_size': [16, 32, 64]      # Batch sizes
        }
    
    def crear_datos_individuales(self):
        return {
            'hidden_layer_1': random.randint(*self.param_ranges['hidden_layer_1']),
            'hidden_layer_2': random.randint(*self.param_ranges['hidden_layer_2']),
            'hidden_layer_3': random.randint(*self.param_ranges['hidden_layer_3']),
            'dropout_rate': random.uniform(*self.param_ranges['dropout_rate']),
            'learning_rate': random.uniform(*self.param_ranges['learning_rate']),
            'batch_size': random.choice(self.param_ranges['batch_size'])
        }
    
    def Crear_poblacion(self, size=8):
        return [self.crear_datos_individuales() for _ in range(size)]
    
    def fitness(self, individual):
        try:
            keras.backend.clear_session()
            
            if self.task == 'classification':
                model = Sequential([
                    Dense(individual['hidden_layer_1'], activation='relu', input_dim=self.input_dim),
                    Dropout(individual['dropout_rate']),
                    Dense(individual['hidden_layer_2'], activation='relu'),
                    Dropout(individual['dropout_rate']),
                    Dense(individual['hidden_layer_3'], activation='relu'),
                    Dense(self.n_classes, activation='softmax')
                ])
                
                model.compile(
                    optimizer=Adam(learning_rate=individual['learning_rate']),
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
            else:
                model = Sequential([
                    Dense(individual['hidden_layer_1'], activation='relu', input_dim=self.input_dim),
                    Dropout(individual['dropout_rate']),
                    Dense(individual['hidden_layer_2'], activation='relu'),
                    Dropout(individual['dropout_rate']),
                    Dense(individual['hidden_layer_3'], activation='relu'),
                    Dense(1, activation='linear')
                ])
                
                model.compile(
                    optimizer=Adam(learning_rate=individual['learning_rate']),
                    loss='mse',
                    metrics=['mae']
                )
            model.fit(
                self.X_train, self.y_train,
                validation_data=(self.X_val, self.y_val),
                epochs=20,
                batch_size=individual['batch_size'],
                verbose=0
            )
            if self.task == 'classification':
                _, score = model.evaluate(self.X_val, self.y_val, verbose=0)
            else:
                score = -model.evaluate(self.X_val, self.y_val, verbose=0)[0]
            #aqui se define el score y se penaliza si es necesario
            return score
        except Exception as e:
            print(f"   Error en fitness: {str(e)}")
            return -999 
    
    def torneo_seleccion(self, poblacion, aptos, k=3):
        selected_idx = random.sample(range(len(poblacion)), k)
        selected_fitnesses = [aptos[i] for i in selected_idx]
        winner_idx = selected_idx[selected_fitnesses.index(max(selected_fitnesses))]
        return poblacion[winner_idx]
    
    def cruzamiento(self, padre1, padre2):
        hijos = {}
        for key in padre1.keys():
            if random.random() < 0.5:
                hijos[key] = padre1[key]
            else:
                hijos[key] = padre2[key]
        return hijos
    
    def mutacion(self, individual, probabiblidad_muta=0.2):
        mutado = individual.copy()
        
        for key in ['hidden_layer_1', 'hidden_layer_2', 'hidden_layer_3']:
            if random.random() < probabiblidad_muta:
                mutado[key] = random.randint(*self.param_ranges[key])
        
        if random.random() < probabiblidad_muta:
            mutado['dropout_rate'] = random.uniform(*self.param_ranges['dropout_rate'])
        
        if random.random() < probabiblidad_muta:
            mutado['learning_rate'] = random.uniform(*self.param_ranges['learning_rate'])
        
        if random.random() < probabiblidad_muta:
            mutado['batch_size'] = random.choice(self.param_ranges['batch_size'])
        
        return mutado
    
    def optimizar_algoritmo(self, generacion=3, tama_poblacion=6):
        print(f"\n[Algoritmo Genético] Gen={generacion}, Pop={tama_poblacion}")
        
        poblacion = self.Crear_poblacion(tama_poblacion)
        mejores_historial = []
        
        for gen in range(generacion):
            aptos = [self.fitness(ind) for ind in poblacion]
            
            best_idx = aptos.index(max(aptos))
            best_fitness = aptos[best_idx]
            mejores_historial.append(best_fitness)
            
            print(f"Gen {gen+1}: los mejores={best_fitness:.4f}")
            
            poblacion_nueva = [poblacion[best_idx]]
            
            while len(poblacion_nueva) < tama_poblacion:
                padre1 = self.torneo_seleccion(poblacion, aptos)
                padre2 = self.torneo_seleccion(poblacion, aptos)
                hijos = self.cruzamiento(padre1, padre2)
                hijos = self.mutacion(hijos)
                poblacion_nueva.append(hijos)
            
            poblacion = poblacion_nueva
        
        final_fitnesses = [self.fitness(ind) for ind in poblacion]
        best_idx = final_fitnesses.index(max(final_fitnesses))
        best_individual = poblacion[best_idx]
        
        print(f"[Algoritmo genético completo] Mejor aptitud={max(final_fitnesses):.4f}")
        return best_individual, mejores_historial
class Predecir_ventas:
    
    def __init__(self, nombre_prod, lookback=3):
        self.nombre_prod = nombre_prod
        self.lookback = lookback
        self.model = None
        self.metrics = {}
    
    def constructor_entrenar(self, X_train, X_test, y_train, y_test, 
                       nombre_prod=None, hiperparametros=None):
        
        if nombre_prod:
            self.nombre_prod = nombre_prod
        
        if hiperparametros is None:
            hiperparametros = {
                'hidden_layer_1': 32,
                'hidden_layer_2': 16,
                'hidden_layer_3': 8,
                'dropout_rate': 0.1,
                'learning_rate': 0.001,
                'batch_size': 4
            }
        
        input_dim = X_train.shape[1]
        
        self.model = Sequential([
            Dense(hiperparametros['hidden_layer_1'], activation='relu', input_dim=input_dim),
            Dropout(hiperparametros['dropout_rate']),
            
            Dense(hiperparametros['hidden_layer_2'], activation='relu'),
            Dropout(hiperparametros['dropout_rate']),
            
            Dense(hiperparametros['hidden_layer_3'], activation='relu'),
            
            Dense(1, activation='linear')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=hiperparametros['learning_rate']),
            loss='mse',
            metrics=['mae']
        )
        
        early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        
        history = self.model.fit(
            X_train, y_train,
            epochs=30,
            batch_size=hiperparametros['batch_size'],
            callbacks=[early_stop],
            verbose=0
        )
        
        train_pred = self.model.predict(X_train, verbose=0).flatten()
        test_pred = self.model.predict(X_test, verbose=0).flatten()
        
        train_mae = mean_absolute_error(y_train, train_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_r2 = r2_score(y_test, test_pred)
        
        self.metrics = {
            'train_mae': train_mae,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2
        }
        
        print(f"[Ventas-{self.nombre_prod}] Medicion de error abs={test_mae:.1f}, R2={test_r2:.3f}")
        return self
    
    def predict(self, ultimos_ventas_meses):
        X = np.array([ultimos_ventas_meses])
        prediction = self.model.predict(X, verbose=0)[0][0]
        return max(0, round(prediction))
    
    def predeccir_next_mes(self, ultimos_ventas_meses):
        return self.predict(ultimos_ventas_meses)


class Sistema_ventas_predicc:
    
    def __init__(self, direccion_csv='shopping_behavior_updated.csv'):
        self.direccion_csv = direccion_csv
        self.preprocessor = ProcesadorDatos(direccion_csv)
        self.sales_models = {}
        self.report = {}
    
    def inicializar(self):
        print("\n" + "="*80)
        print("SISTEMA DE PREDICCION DE VENTAS")
        print("="*80)
        
        self.preprocessor.load_data()
        stats = self.preprocessor.Analisis_datos()
        
        return stats
    
    def modelo_ventas_entrena(self, nombre_prod, usar_opti_genetico=False):
        sales_pivot, _ = self.preprocessor.Preparacion_prediccion_ventas()
        
        X_train, X_test, y_train, y_test = \
            self.preprocessor.Productos_secuencia(sales_pivot, nombre_prod)
        
        hiperparametros = None
        
        if usar_opti_genetico and len(X_train) > 5:
            split_idx = int(0.8 * len(X_train))
            X_t, X_v = X_train[:split_idx], X_train[split_idx:]
            y_t, y_v = y_train[:split_idx], y_train[split_idx:]
            
            ga = Algoritmo_Genetico(
                X_t, y_t, X_v, y_v,
                task='regression',
                n_classes=1
            )
            hiperparametros, _ = ga.optimizar_algoritmo(generacion=3, tama_poblacion=4)
        
        model = Predecir_ventas(nombre_prod)
        model.constructor_entrenar(X_train, X_test, y_train, y_test, nombre_prod, hiperparametros)
        
        self.sales_models[nombre_prod] = model
        
        if 'sales' not in self.report:
            self.report['sales'] = {}
        self.report['sales'][nombre_prod] = model.metrics
    
    def train_all_models(self, usar_opti_genetico=False, mejores_prod=5):
        print("\n[Entrenando modelos de ventas]")
        
        sales_pivot, mejores_prod_ventas = self.preprocessor.Preparacion_prediccion_ventas()
        
        print(f"Entrenando {mejores_prod} productos...")
        for idx, nombre_prod in enumerate(mejores_prod_ventas.head(mejores_prod).index, 1):
            print(f"[{idx}/{mejores_prod}] {nombre_prod}...")
            self.modelo_ventas_entrena(nombre_prod, usar_opti_genetico)
        
        print("\n[Entrenamiento Completo]")
    
    def predecir_ventas(self, nombre_prod, ultimos_ventas_meses):
        if nombre_prod not in self.sales_models:
            raise ValueError(f"Modelo de ventas no entrenado para {nombre_prod}")
        
        prediction = self.sales_models[nombre_prod].predict(ultimos_ventas_meses)
        
        return {
            'product': nombre_prod,
            'last_3_months': ultimos_ventas_meses,
            'predicted_next_month': prediction
        }
    
    def reporte_ventas(self):
        print("\n" + "="*80)
        print("REPORTE DE MODELOS DE VENTAS")
        print("="*80)
        
        if 'sales' in self.report:
            print(f"\nProductos entrenados: {len(self.report['sales'])}")
            for product, metrics in self.report['sales'].items():
                print(f"\n{product}:")
                print(f"  Medicion de error absoluto medio: {metrics['test_mae']:.2f}")
                print(f"  Medicion de error cuadratico medio: {metrics['test_rmse']:.2f}")
                print(f"  Medicion de coeficiente de determinacion: {metrics['test_r2']:.3f}")


# DESDE AQUÍ EMPIEZA LO DE LA INTERFAZ
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class SalesGUI:
    def __init__(self, root, system):
        self.system = system
        self.root = root
        self.root.title("Predicción de Ventas")
        self.root.geometry("1050x700")
        self.root.resizable(False, False)
        self.root.configure(bg="#F5F7FA")

        self.Configurar_estilos()
        self.crear_layou()

    def Configurar_estilos(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 22, "bold"),
            foreground="#1E88E5",
            background="#F5F7FA"
        )

        style.configure(
            "Card.TFrame",
            background="#FFFFFF",
            padding=15,
            relief="raised"
        )

        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 11, "bold"),
            foreground="white",
            background="#1E88E5",
            padding=10
        )

        style.map(
            "Primary.TButton",
            background=[("active", "#1565C0")]
        )

    #INTERFAZ 
    def crear_layou(self):

        # -------- TÍTULO ----------
        ttk.Label(
            self.root,
            text="Sistema de Predicción de Ventas",
            style="Title.TLabel"
        ).pack(pady=15)

        # ------ CONTROLES DE ENTRENAMIENTO --------
        cart_entrenamiento = ttk.Frame(self.root, style="Card.TFrame")
        cart_entrenamiento.pack(padx=30, pady=10, fill="x")

        ttk.Label(cart_entrenamiento, text="Productos a entrenar:", font=("Segoe UI", 11)).grid(
            row=0, column=0, padx=10, pady=10, sticky="w"
        )

        self.vari_cont_prod = tk.IntVar(value=6)

        self.count_combo = ttk.Combobox(
            cart_entrenamiento,
            values=[6, 10],
            width=25,
            state="readonly"
        )
        self.count_combo.set(6)
        self.count_combo.grid(row=0, column=1, padx=10)

        ttk.Button(
            cart_entrenamiento,
            text=" Reentrenar modelos",
            style="Primary.TButton",
            command=self.modelos_reentrenar
        ).grid(row=0, column=2, padx=10)

        # ------- TARJETA DE PREDICCIÓN ---------
        cart_prediccion = ttk.Frame(self.root, style="Card.TFrame")
        cart_prediccion.pack(padx=30, pady=10, fill="x")

        ttk.Label(cart_prediccion, text="Producto:", font=("Segoe UI", 11)).grid(
            row=0, column=0, padx=10, pady=10, sticky="w"
        )

        self.product_combo = ttk.Combobox(
            cart_prediccion,
            values=list(self.system.sales_models.keys()),
            state="readonly",
            width=30
        )
        self.product_combo.current(0)
        self.product_combo.grid(row=0, column=1, padx=10)

        # Selector de mes para predicción
        ttk.Label(cart_prediccion, text="Predecir para mes:", font=("Segoe UI", 11)).grid(
            row=1, column=0, padx=10, pady=10, sticky="w"
        )

        self.meses_nombres = [
            "Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
            "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"
        ]

        self.mes_combo = ttk.Combobox(
            cart_prediccion,
            values=self.meses_nombres,
            state="readonly",
            width=30
        )
        self.mes_combo.current(0)
        self.mes_combo.grid(row=1, column=1, padx=10)

        ttk.Button(
            cart_prediccion,
            text=" Predecir",
            style="Primary.TButton",
            command=self.ejecutar_predicc
        ).grid(row=1, column=2, padx=10)

        # -- RESULTADOS ----------
        info = ttk.Frame(self.root)
        info.pack(pady=10)

        self.months_label = ttk.Label(info, text="Meses usados: -")
        self.months_label.pack(anchor="w")

        self.result_label = ttk.Label(
            info,
            text="Predicción próximo mes: -",
            font=("Segoe UI", 13, "bold")
        )
        self.result_label.pack(anchor="w")

        self.trend_label = ttk.Label(info, text="")
        self.trend_label.pack(anchor="w")

        # ---------- GRÁFICA ----------
        graph_frame = ttk.Frame(self.root)
        graph_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        self.figure = plt.Figure(figsize=(8, 4))
        self.ax = self.figure.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # REENTRENAR 
    def modelos_reentrenar(self):
        seleccion = self.count_combo.get()

        if seleccion == "Todos":
            top_n = None
        else:
            top_n = int(seleccion)

        self.system.train_all_models(
            usar_opti_genetico=False,
            mejores_prod=top_n
        )

        # Actualizar lista de productos
        self.product_combo["values"] = list(self.system.sales_models.keys())
        self.product_combo.current(0)

        self.result_label.config(
            text="Modelos reentrenados correctamente",
            foreground="blue"
        )

    #  PREDICCIÓN 
    def ejecutar_predicc(self):
        try:
            product = self.product_combo.get()
            mes_seleccionado = self.mes_combo.current() + 1

            sales_pivot, _ = self.system.preprocessor.Preparacion_prediccion_ventas()
            ventas = sales_pivot.loc[product].values.astype(int)

            # Calcular los índices de los meses a usar
            if mes_seleccionado >= 4:
                mes_idx_1 = mes_seleccionado - 3
                mes_idx_2 = mes_seleccionado - 2
                mes_idx_3 = mes_seleccionado - 1
            else:
                mes_idx_1 = (mes_seleccionado - 3) % 12
                mes_idx_2 = (mes_seleccionado - 2) % 12
                mes_idx_3 = (mes_seleccionado - 1) % 12
            
            indices = [mes_idx_1 - 1, mes_idx_2 - 1, mes_idx_3 - 1]
            ventas_ultimos = [ventas[i] for i in indices]

            # Obtener nombres de los meses
            meses = [
                self.meses_nombres[(mes_seleccionado - 3 - 1) % 12],
                self.meses_nombres[(mes_seleccionado - 2 - 1) % 12],
                self.meses_nombres[(mes_seleccionado - 1 - 1) % 12]
            ]
            mes_prediccion = self.meses_nombres[mes_seleccionado - 1]

            resultado = self.system.predecir_ventas(product, ventas_ultimos)
            prediccion = resultado["predicted_next_month"]

            self.months_label.config(
                text=f"Meses usados: {', '.join(meses)}"
            )

            self.result_label.config(
                text=f"Predicción para {mes_prediccion}: {prediccion} unidades",
                foreground="green"
            )

            if prediccion < ventas_ultimos[-1]:
                self.trend_label.config(
                    text="Tendencia a la BAJA en ventas",
                    foreground="red"
                )
            else:
                self.trend_label.config(
                    text="Tendencia estable o al ALZA",
                    foreground="green"
                )

            self.ax.clear()
            # Graficar los 3 meses históricos
            self.ax.plot(meses, ventas_ultimos, marker="o", label="Ventas reales", linewidth=2)
            # Graficar la predicción
            self.ax.plot([meses[-1], mes_prediccion], [ventas_ultimos[-1], prediccion], 
                        marker="o", color="red", linestyle="--", label="Predicción", linewidth=2)
            self.ax.set_xlabel("Mes", fontsize=11)
            self.ax.set_ylabel("Ventas (unidades)", fontsize=11)
            self.ax.set_title(f"Predicción de ventas para {product}", fontsize=12, fontweight="bold")
            self.ax.legend()
            self.ax.grid(True, alpha=0.3)
            self.figure.tight_layout()
            self.canvas.draw()

        except Exception as e:
            self.result_label.config(text=f"Error: {e}", foreground="red")

# MAIN 
if __name__ == "__main__":

    system = Sistema_ventas_predicc("shopping_behavior_updated.csv")
    system.inicializar()

    system.train_all_models(
        usar_opti_genetico=False,
        mejores_prod=6
    )

    root = tk.Tk()
    app = SalesGUI(root, system)
    root.mainloop()
