# Aprendiendo Machine Learning

Este es un repositorio donde iré añadiendo lo que aprenda sobre aprendizaje automático (machine learning, enfocado en reinforcement learning).
Más adelante añadiré algunos modelos.

Es material de estudio: código sencillo, comentado y ordenado por unidades para que otras personas puedan aprender con él.

## Objetivo final

Crear **pequeñas IAs** que demuestren lo aprendido, como proyectos de fin de curso.

## Contenido

| Carpeta o archivo | Qué hay |
|---|---|
| `Unidad_1_fundamentos/` | Arrays con NumPy y una neurona |
| `Unidad_2_calculo_y_derivadas/` | Derivadas, comprobación numérica y descenso de gradiente |
| `Unidad_3_inicio_pytorch/` | Autograd y bucle de entrenamiento en PyTorch |
| `Unidad_4_redes_neuronales_multicapa/` | ReLU, varias neuronas, dos capas y retropropagación |
| `Todo_el_codigo_DD-MM-AA.py` | Varias unidades reunidas en un solo archivo; de vez en cuando subiré uno nuevo |
| `version_de_librerias.txt` | Versiones que uso |
| `AGENTS.md` | Instrucciones para que un agente de IA te enseñe con este repo |

## Cómo ejecutarlo

Yo uso Linux como entorno, Python 3.14, NumPy 2.5.5, PyTorch 2.15.0 y Gymnasium 1.4.0.

```bash
git clone <https://github.com/Solrac-25/ml-rl.git>
cd <ml-rl>
python -m venv .venv
source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install numpy torch gymnasium
```

Para usar tu GPU, mira en [pytorch.org](https://pytorch.org) qué orden de instalación te corresponde. Los ejercicios actuales funcionan en CPU.

## Estudiar con un agente de IA

El repositorio incluye `AGENTS.md`, con las instrucciones para que un agente haga de profesor. Primero te preguntará cómo quieres estudiar.

- **Agente con acceso a tus archivos:** clona el repo y ábrelo en la carpeta.
- **Chat que admite adjuntos:** en GitHub pulsa **Code → Download ZIP** y sube el ZIP.

No todos los agentes leen `AGENTS.md` por su cuenta, así que empieza con este mensaje:

> Lee el archivo AGENTS.md de este repositorio y síguelo. Quiero empezar a estudiar.

Si tu chat no abre archivos ZIP, sube `AGENTS.md` y el `Todo_el_codigo` más reciente.

## Licencia

MIT. Consulta el archivo `LICENSE`.
