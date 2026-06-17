# STEM Data Analysis & Engineering Localization Pipelines

This repository hosts open-source frameworks for processing quantitative engineering datasets, validating code-based structural simulations, and evaluating technical NLP workflows for machine learning alignment.

---

## 💻 Case Study 1: Validating Structural Python Code (Data Analysis)

AI models frequently hallucinate array indexing or structural formulas when writing engineering scripts. This benchmark illustrates how a domain expert audits and corrects model-generated code for structural data analysis.

### 📥 Task Prompt Sent to LLM
> "Write a Python script using NumPy to calculate the natural frequencies of a multi-degree-of-freedom (MDOF) shear building. The building has 3 floors, each with a mass of 50,000 kg and a lateral stiffness of 30,000 kN/m. Construct the Mass (M) and Stiffness (K) matrices, solve the eigenvalue problem, and output the angular frequencies ($\omega$)."

### 🤖 Flawed AI Model Code (Rejected)
```python
import numpy as np
from scipy.linalg import eig

# Erroneous Matrix Construction
M = np.array([[50000, 50000, 50000]]) # Flaw 1: Created a 1D array instead of a diagonal matrix
K = np.array([[30000, -30000, 0],
              [-30000, 60000, -30000],
              [0, -30000, 30000]]) # Flaw 2: Incorrect stiffness boundary conditions for a shear building

# Solving eigenvalue problem
eigenvalues, eigenvectors = eig(K, M)
frequencies = np.sqrt(eigenvalues)
print("Frequencies:", frequencies)import numpy as np
from scipy.linalg import eigh

# Correct Structural Parameter Matrices (SI Units: kg, N/m)
m_floor = 50000
k_story = 30000 * 1000  # Convert kN/m to N/m

M = np.diag([m_floor, m_floor, m_floor])

K = np.array([
    [2*k_story,  -k_story,         0],
    [ -k_story, 2*k_story,  -k_story],
    [        0,  -k_story,   k_story]
])

# Use eigh for real symmetric matrices (guarantees real, stable eigenvalues)
eigenvalues, _ = eigh(K, M)
angular_frequencies = np.sqrt(eigenvalues)

print(f"Verified Angular Frequencies (rad/s): {angular_frequencies}")

