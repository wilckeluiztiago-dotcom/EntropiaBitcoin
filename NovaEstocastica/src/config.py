# -*- coding: utf-8 -*-
"""
Módulo: config.py
Descrição: Configurações globais e parâmetros do modelo de previsão de Bitcoin
           baseado em Dinâmica Estocástica MaxEnt.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
from datetime import datetime

# =============================================================================
# PARÂMETROS GLOBAIS DO MODELO
# =============================================================================

@dataclass
class ParametrosModelo:
    """Classe de configuração para parâmetros do modelo estocástico MaxEnt."""
    
    # --- Parâmetros de Dados ---
    simbolo_bitcoin: str = "BTC-USD"
    data_inicio: str = "2020-01-01"
    data_fim: str = "2024-12-31"
    
    # --- Parâmetros do Propagador Estocástico ---
    eta_inicial: float = 1.0  # Multiplicador de Lagrange inicial (1/T_info)
    sigma_acao: float = 0.1  # Desvio padrão da densidade de estados Gaussiana
    lambda_regularizacao: float = 0.01  # Regularização da ação
    
    # --- Parâmetros de Temperatura de Informação ---
    janela_volatilidade: int = 21  # Dias para cálculo de volatilidade
    fator_escala_eta: float = 10.0  # Fator de escala para η(t)
    
    # --- Parâmetros de Simulação Monte Carlo ---
    numero_simulacoes: int = 1000
    horizonte_previsao: int = 30  # Dias de previsão futura
    semente_aleatoria: int = 42
    
    # --- Parâmetros de Ação de Mercado ---
    peso_variacao_preco: float = 1.0
    peso_volatilidade: float = 0.5
    peso_volume: float = 0.1
    
    # --- Parâmetros de Validação ---
    proporcao_treino: float = 0.8
    numero_folds: int = 5
    
    # --- Parâmetros de Visualização ---
    largura_figura: int = 14
    altura_figura: int = 8
    dpi_figura: int = 150
    estilo_grafico: str = "seaborn-v0_8-darkgrid"
    
    # --- Diretórios ---
    diretorio_graficos: str = "resultados/graficos"
    diretorio_dados: str = "resultados/dados"


# =============================================================================
# CONSTANTES FÍSICAS E MATEMÁTICAS
# =============================================================================

@dataclass
class ConstantesMatematicas:
    """Constantes matemáticas utilizadas no modelo."""
    
    # Constante de Boltzmann normalizada (para analogia termodinâmica)
    k_boltzmann: float = 1.0
    
    # Número de Euler
    euler: float = np.e
    
    # Pi
    pi: float = np.pi
    
    # Tolerância numérica
    epsilon: float = 1e-10
    
    # Limites de integração
    limite_inferior_integracao: float = -50.0
    limite_superior_integracao: float = 50.0
    
    # Número de pontos para integração numérica
    numero_pontos_integracao: int = 1000


# =============================================================================
# PARÂMETROS DE ENTROPIA
# =============================================================================

@dataclass
class ParametrosEntropia:
    """Parâmetros para cálculos de entropia de Shannon."""
    
    # Número de bins para histograma de retornos
    numero_bins: int = 50
    
    # Método de estimativa de entropia: 'histogram', 'kde', 'plugin'
    metodo_estimativa: str = "histogram"
    
    # Largura de banda para KDE (se usado)
    largura_banda_kde: Optional[float] = None
    
    # Fator de suavização
    fator_suavizacao: float = 1e-10


# =============================================================================
# PARÂMETROS DE DENSIDADE DE ESTADOS
# =============================================================================

@dataclass
class ParametrosDensidadeEstados:
    """Parâmetros para densidade de estados g(A)."""
    
    # Tipo de densidade: 'gaussiana', 'exponencial', 'power_law'
    tipo_densidade: str = "gaussiana"
    
    # Parâmetros da Gaussiana
    acao_minima: float = 0.0
    variancia_acao: float = 1.0
    
    # Parâmetros para power law
    expoente_power_law: float = 2.0
    
    # Número de pontos para discretização
    numero_pontos_discretizacao: int = 500


# =============================================================================
# INSTÂNCIAS GLOBAIS
# =============================================================================

# Configurações padrão
PARAMETROS = ParametrosModelo()
CONSTANTES = ConstantesMatematicas()
ENTROPIA = ParametrosEntropia()
DENSIDADE = ParametrosDensidadeEstados()


def configurar_numpy() -> None:
    """Configura o NumPy para reprodutibilidade."""
    np.random.seed(PARAMETROS.semente_aleatoria)
    np.set_printoptions(precision=6, suppress=True)


def obter_timestamp() -> str:
    """Retorna timestamp atual formatado."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def validar_parametros() -> bool:
    """Valida os parâmetros do modelo."""
    valido = True
    
    if PARAMETROS.eta_inicial <= 0:
        print("ERRO: eta_inicial deve ser positivo")
        valido = False
    
    if PARAMETROS.sigma_acao <= 0:
        print("ERRO: sigma_acao deve ser positivo")
        valido = False
    
    if PARAMETROS.numero_simulacoes < 100:
        print("AVISO: Recomendado usar pelo menos 100 simulações Monte Carlo")
    
    if PARAMETROS.proporcao_treino <= 0 or PARAMETROS.proporcao_treino >= 1:
        print("ERRO: proporcao_treino deve estar entre 0 e 1")
        valido = False
    
    return valido


if __name__ == "__main__":
    print("=== Configurações do Modelo MaxEnt para Bitcoin ===")
    print(f"\nParâmetros do Modelo:")
    print(f"  - Símbolo: {PARAMETROS.simbolo_bitcoin}")
    print(f"  - Período: {PARAMETROS.data_inicio} a {PARAMETROS.data_fim}")
    print(f"  - η inicial: {PARAMETROS.eta_inicial}")
    print(f"  - Simulações MC: {PARAMETROS.numero_simulacoes}")
    print(f"  - Horizonte: {PARAMETROS.horizonte_previsao} dias")
    print(f"\nValidação: {'OK' if validar_parametros() else 'FALHOU'}")
