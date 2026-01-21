# Modelo de Previsão de Bitcoin baseado em Dinâmica Estocástica MaxEnt

**Autor:** Luiz Tiago Wilcke

---

## 📖 Descrição

Este projeto implementa um modelo matemático inovador para **previsão de preço do Bitcoin** baseado na teoria de **Dinâmica Estocástica por Máxima Entropia (MaxEnt)** aplicada ao espaço de ação.

A abordagem é fundamentada no princípio de que sistemas físicos e financeiros evoluem de forma que a entropia de informação seja maximizada, sujeita a restrições sobre a ação média.

---

## 🧮 Fundamento Teórico

### Equações Fundamentais

O modelo utiliza as seguintes equações fundamentais:

#### 1. Propagador de Transição

A probabilidade de transição do preço de um estado *a* para um estado *b* é dada por:

$$p(b|a) = \int dA \, g(A,b) \, e^{-\eta A}$$

onde:
- **g(A, b)** é a densidade de estados no espaço de ação
- **η** é o multiplicador de Lagrange (inverso da temperatura de informação)
- **A** é a ação total da trajetória

#### 2. Temperatura de Informação

$$T_{info} = \frac{1}{\eta}$$

A temperatura de informação mede a "incerteza efetiva" do mercado:
- **Alta T_info**: mercado imprevisível, alta entropia
- **Baixa T_info**: mercado mais determinístico

#### 3. Ação Livre

Análoga à energia livre na termodinâmica:

$$\mathcal{F} = \langle A \rangle - T_{info} \cdot S$$

onde:
- **⟨A⟩** é a ação média
- **S** é a entropia de Shannon

#### 4. Densidade de Estados Gaussiana

No regime difusivo:

$$g(A) \propto \exp\left(-\frac{(A - A_{min})^2}{2\sigma^2}\right)$$

#### 5. Ação de Mercado

Para o Bitcoin, a ação é definida como:

$$A_{mercado} = \int_0^T \left[ \frac{1}{2} \left(\frac{d \ln P}{dt}\right)^2 + V(P, t) \right] dt$$

Esta fórmula integra:
- Termo cinético: variação do log-preço
- Termo potencial: custos de liquidez e volatilidade

---

## 📁 Estrutura do Projeto

```
NovaEstocastica/
├── src/
│   ├── __init__.py           # Inicialização do pacote
│   ├── config.py             # Configurações e parâmetros globais
│   ├── dados_bitcoin.py      # Coleta e processamento de dados
│   ├── entropia_shannon.py   # Cálculos de entropia de Shannon
│   ├── densidade_estados.py  # Densidade de estados g(A)
│   ├── propagador_estocastico.py  # Propagador MaxEnt
│   ├── acao_mercado.py       # Função de ação de mercado
│   ├── temperatura_informacao.py  # Temperatura de informação
│   ├── simulacao_monte_carlo.py   # Simulação Monte Carlo
│   ├── modelo_previsao.py    # Modelo de previsão principal
│   ├── validacao.py          # Métricas de validação
│   └── visualizacao.py       # Geração de gráficos
├── resultados/
│   ├── graficos/             # Gráficos gerados
│   └── dados/                # Resultados numéricos (CSV)
├── main.py                   # Script principal
├── requirements.txt          # Dependências
├── README.md                 # Este arquivo

```

---

## 🚀 Instalação e Uso

### Pré-requisitos

- Python 3.8+
- pip

### Instalação

```bash
# Clonar ou acessar o diretório
cd NovaEstocastica

# Instalar dependências
pip install -r requirements.txt
```

### Execução

```bash
python main.py
```

O script executará automaticamente:
1. Carregamento de dados do Bitcoin
2. Análise de entropia de Shannon
3. Cálculo da temperatura de informação
4. Simulação Monte Carlo
5. Geração de previsões
6. Criação de gráficos
7. Salvamento de resultados numéricos

---

## 📊 Gráficos Gerados

O modelo gera 10 gráficos profissionais:

1. **Série Temporal do Bitcoin** - Histórico completo de preços
2. **Distribuição de Retornos** - Histograma com ajuste Gaussiano
3. **Densidade de Estados g(A)** - Visualização no espaço de ação
4. **Temperatura de Informação** - Evolução temporal de T_info
5. **Entropia de Shannon** - Entropia móvel do mercado
6. **Simulação Monte Carlo** - Cenários de preço futuros
7. **Previsão Completa** - Previsão com intervalos de confiança
8. **Ação de Mercado** - Série temporal da ação A(t)
9. **Volatilidade Realizada** - Evolução da volatilidade
10. **Comparação de Modelos** - GBM vs MaxEnt

---

## 📈 Resultados Numéricos

Os seguintes arquivos CSV são gerados:

| Arquivo | Conteúdo |
|---------|----------|
| `estatisticas_dados.csv` | Estatísticas descritivas dos dados |
| `resultados_monte_carlo.csv` | Métricas da simulação Monte Carlo |
| `previsao_bitcoin.csv` | Série de previsão com percentis |
| `trajetorias_amostra.csv` | Amostra de trajetórias simuladas |
| `metricas_modelo.csv` | Métricas calculadas do modelo |

---

## 🔧 Parâmetros Configuráveis

Edite `src/config.py` para ajustar:

```python
# Dados
simbolo_bitcoin: str = "BTC-USD"
data_inicio: str = "2020-01-01"
data_fim: str = "2024-12-31"

# Modelo
eta_inicial: float = 1.0        # Multiplicador de Lagrange
sigma_acao: float = 0.1         # Variância da densidade de estados
janela_volatilidade: int = 21   # Janela para volatilidade

# Monte Carlo
numero_simulacoes: int = 1000
horizonte_previsao: int = 30    # Dias de previsão
```

---

## 🧪 Metodologia

### 1. Coleta de Dados
- Dados via Yahoo Finance (yfinance)
- Processamento de OHLCV
- Cálculo de retornos, volatilidade e métricas

### 2. Análise de Entropia
- Entropia de Shannon para distribuição de retornos
- Entropia móvel temporal
- Eficiência entrópica

### 3. Temperatura de Informação
- T_info dinâmica baseada em volatilidade e volume
- Classificação de regimes (quente/morno/frio)

### 4. Simulação Monte Carlo
- Modelo híbrido (GBM + saltos)
- Calibração com dados históricos
- Geração de cenários de preço

### 5. Previsão
- Integração de todos os componentes
- Intervalos de confiança (50%, 80%, 95%)
- Métricas de risco (VaR, CVaR)

---


```

---

## 📝 Licença

Este projeto é de código aberto para fins educacionais e de pesquisa.

---

## 👤 Autor

**Luiz Tiago Wilcke**


