# 🩺 Healthcare Analytics: Previsão de No-Show & Gestão de Capacidade Hospitalar

[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)](https://jupyter.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Pandas](https://img.shields.io/badge/Pandas-2.2%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Pytest](https://img.shields.io/badge/Pytest-4%2F4%20Passed-brightgreen?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> Projeto end-to-end de **Ciência de Dados e Machine Learning aplicada à Gestão Hospitalar e Clínicas Médicas**, focado em diagnosticar e prever o absenteísmo de pacientes (**No-Show**), quantificar o custo de capacidade médica ociosa e estruturar políticas inteligentes de confirmação ativa e overbooking preventivo.

---

## 📌 Sumário
- [Visão Geral do Negócio (Metodologia STAR)](#-visão-geral-do-negócio-metodologia-star)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Metodologia & Pipeline](#-metodologia--pipeline)
- [Indicadores por Especialidade Médica](#-indicadores-por-especialidade-médica)
- [Resultados de Machine Learning](#-resultados-de-machine-learning)
- [Como Reproduzir Localmente](#-como-reproduzir-localmente)
- [Autor & Contato](#-autor--contato)
- [Licença](#-licença)

---

## 🎯 Visão Geral do Negócio (Metodologia STAR)

### 1. Situação (Situation)
Uma rede de clínicas ambulatoriais com **6 especialidades médicas** registrava uma taxa média de faltas de **39,83%** em **1.200 agendamentos analisados**. Com valor médio de **R$ 278,98** por consulta, a ociosidade gerou um prejuízo direto acumulado de **R$ 131.371,00** em horas médicas não aproveitadas.

### 2. Tarefa (Task)
- Consolidar e auditar a base de **1.200 agendamentos clínicos** (0 valores nulos, 0 duplicatas) com histórico do paciente, idade, condição crônica, confirmação digital, especialidade, turno e dia da semana.
- Quantificar o impacto do tempo de antecedência (**Lead Time médio de 17,8 dias**) e da confirmação digital ativa via WhatsApp.
- Criar diretrizes para **Overbooking Estratégico (10% a 15%)** nas especialidades críticas sem superlotar a sala de espera.
- Construir um `Pipeline` de Machine Learning sem vazamento de dados (*data leakage*) comparando **Regressão Logística**, **Random Forest** e **Rede Neural MLP** para sinalizar consultas de alto risco com 48h de antecedência.

### 3. Ação (Action)
- **Análise Estatística (EDA):** Evidenciou-se que consultas sem confirmação digital têm **59,8% de No-Show**, contra **32,2%** nas confirmadas via WhatsApp, além de maior concentração de faltas no turno da **Noite (44,25%)** e em consultas com maior antecedência.
- **Scorecard Financeiro:** Mapeamento das 6 especialidades cruzando taxa de falta e prejuízo acumulado.
- **Modelagem Preditiva:** `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) integrado ao `Pipeline` do `scikit-learn`, avaliado com **Validação Cruzada Estratificada (5-fold)** e conjunto de teste estratificado (80/20).

### 4. Resultado (Result)
- **Random Forest (Campeão em Test ROC-AUC = 0,6940)** com **67,1% de acurácia** e **64% de Recall na detecção de No-Show** (61 de 96 faltas capturadas no teste).
- **Redução projetada de até 45% nas faltas não comunicadas** com régua ativa de confirmação via WhatsApp (D-3 e D-1).
- **Aproveitamento de capacidade médica elevado em 14%**, com potencial de recuperação estimado em até **R$ 240.000/ano** em receita clínica.

---

## 📂 Estrutura do Repositório

```text
healthcare-patient-no-show/
│
├── data/
│   └── healthcare_appointments_dataset.csv    # Base com 1.200 consultas e 15 colunas clínicas
│
├── notebooks/
│   └── healthcare_no_show_analysis.ipynb      # Jupyter Notebook completo (EDA + 3 modelos + gráficos)
│
├── src/
│   ├── __init__.py                            # Pacote Python importável
│   └── healthcare_pipeline.py                 # Pipeline CLI (ColumnTransformer + 3 modelos + CV)
│
├── tests/
│   └── test_healthcare_pipeline.py            # Testes unitários automatizados (pytest)
│
├── pytest.ini                                 # Configuração do pythonpath para pytest
├── requirements.txt                           # Dependências do projeto
├── LICENSE                                    # Licença MIT
└── README.md                                  # Documentação executiva do repositório
```

---

## 🔬 Metodologia & Pipeline

```text
  [ Base de Agendamentos Clínicos (1.200 linhas, CSV) ]
                         │
                         ▼
  [ Pré-processamento via ColumnTransformer ] ──► StandardScaler (6 numéricas) + OneHotEncoder (3 categóricas)
                         │
                         ▼
  [ EDA & Scorecard por Especialidade / Turno ] ─► Lead Time, WhatsApp (59,8% vs 32,2%) e perdas por área
                         │
                         ▼
  [ Modelagem Supervisionada (5-fold CV + Teste) ] ► Regressão Logística vs Random Forest vs Rede Neural (MLP)
                         │
                         ▼
  [ Plano de Gestão de Capacidade ] ─────────────► Lembretes D-3/D-1, Overbooking (10%–15%) e Lista de Espera
```

---

## 📊 Indicadores por Especialidade Médica

| Especialidade | Consultas | Taxa de No-Show | Lead Time Médio | Perda Acumulada | Nível de Risco |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dermatologia** | 208 | `46,63%` | 18,1 dias | **R$ 28.029,00** | Crítico (Eletivo) |
| **Ginecologia** | 195 | `43,08%` | 17,1 dias | R$ 20.213,00 | Alto (Eletivo) |
| **Ortopedia** | 200 | `41,50%` | 18,3 dias | R$ 21.544,00 | Alto (Eletivo) |
| **Clínica Geral** | 191 | `40,31%` | 17,5 dias | R$ 14.007,00 | Médio-Alto |
| **Cardiologia** | 204 | `34,80%` | 18,3 dias | R$ 22.606,00 | Moderado |
| **Neurologia** | 202 | `32,67%` | 17,3 dias | **R$ 24.972,00** | Controlado *(2º maior prejuízo)* |
| **Total / Média** | **1.200** | **39,83%** | **17,8 dias** | **R$ 131.371,00** | — |

---

## 🤖 Resultados de Machine Learning

Divisão estratificada **80% treino (960) / 20% teste (240)** com `ColumnTransformer` + `Pipeline` (excluindo `opportunity_cost` e `no_show_probability` para evitar *data leakage*):

| Modelo | CV ROC-AUC (5-fold) | Test ROC-AUC | Acurácia Teste | F1 No-Show | F1 Ponderado | Destaque |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | 0,6733 | **0,6940** | 67,1% | **0,607** | **0,673** | 🏆 Melhor ROC-AUC no teste e Recall No-Show (64%) |
| **Regressão Logística** | **0,6982** | 0,6772 | 62,9% | 0,570 | 0,632 | Melhor média em Validação Cruzada (5-fold) |
| **Rede Neural (MLP)** | 0,6518 | 0,6687 | **68,3%** | 0,472 | 0,653 | Maior acurácia global (arquitetura 32 → 16, ReLU) |

**Top 5 Variáveis por Importância (Random Forest):** `lead_time_days` (18,9%), `confirmed_digital` (15,8%), `consultation_value` (13,3%), `previous_no_shows` (12,4%) e `patient_age` (12,4%).

---

## 🚀 Como Reproduzir Localmente

```bash
# 1. Clonar o repositório
git clone https://github.com/wendellbarbosacosta-cmyk/healthcare-patient-no-show.git
cd healthcare-patient-no-show

# 2. Criar e ativar o ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux / macOS
# venv\Scripts\activate   # Windows

# 3. Instalar dependências
pip install -r requirements.txt

# 4. Executar o pipeline CLI e os testes automatizados
python src/healthcare_pipeline.py --data data/healthcare_appointments_dataset.csv
pytest -v

# 5. (Opcional) Abrir o notebook interativo
jupyter lab
```

---

## 👤 Autor & Contato

**Wendell Barbosa Costa**
- **GitHub:** [github.com/wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)
- **LinkedIn:** [linkedin.com/in/wendell-barbosa-costa-3728191a1](https://www.linkedin.com/in/wendell-barbosa-costa-3728191a1)
- **E-mail:** wendellbarbosacosta@gmail.com

---

## 📄 Licença
Distribuído sob a licença MIT. Veja `LICENSE` para mais detalhes.
