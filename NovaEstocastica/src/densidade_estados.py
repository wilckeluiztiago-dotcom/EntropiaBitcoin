# -*- coding: utf-8 -*-
"""
Módulo: densidade_estados.py
Descrição: Implementação da densidade de estados g(A) no espaço de ação.
           Equação fundamental: p(b|a) = ∫ dA g(A,b) e^{-ηA}
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, Callable
from scipy import integrate
from scipy.special import gamma, factorial
from scipy.stats import norm, expon
import warnings

from .config import PARAMETROS, CONSTANTES, DENSIDADE


class DensidadeEstados:
    """
    Classe para cálculo da densidade de estados g(A) no espaço de ação.
    
    A densidade de estados representa o número de configurações do sistema
    com uma dada ação A. No contexto do mercado, representa a "degenerescência"
    de trajetórias de preço com mesmo custo de ação.
    """
    
    def __init__(
        self,
        tipo: str = None,
        acao_minima: float = None,
        variancia: float = None
    ):
        """
        Inicializa a densidade de estados.
        
        Args:
            tipo: Tipo de densidade ('gaussiana', 'exponencial', 'power_law')
            acao_minima: Ação mínima (clássica)
            variancia: Variância da distribuição
        """
        self.tipo = tipo or DENSIDADE.tipo_densidade
        self.acao_minima = acao_minima if acao_minima is not None else DENSIDADE.acao_minima
        self.variancia = variancia if variancia is not None else DENSIDADE.variancia_acao
        self.numero_pontos = DENSIDADE.numero_pontos_discretizacao
        
        # Parâmetros derivados
        self.sigma = np.sqrt(self.variancia)
        
    def calcular_densidade(self, acao: np.ndarray) -> np.ndarray:
        """
        Calcula g(A) para um array de valores de ação.
        
        Args:
            acao: Array de valores de ação
            
        Returns:
            Array com densidade de estados
        """
        if self.tipo == 'gaussiana':
            return self._densidade_gaussiana(acao)
        elif self.tipo == 'exponencial':
            return self._densidade_exponencial(acao)
        elif self.tipo == 'power_law':
            return self._densidade_power_law(acao)
        else:
            return self._densidade_gaussiana(acao)
    
    def _densidade_gaussiana(self, acao: np.ndarray) -> np.ndarray:
        """
        Densidade de estados Gaussiana centrada na ação mínima.
        
        g(A) ∝ exp(-(A - A_min)² / (2σ²))
        
        Esta forma corresponde ao regime difusivo.
        
        Args:
            acao: Valores de ação
            
        Returns:
            Densidade de estados
        """
        # Normalização
        normalizacao = 1.0 / (self.sigma * np.sqrt(2 * np.pi))
        
        # Densidade Gaussiana
        expoente = -((acao - self.acao_minima) ** 2) / (2 * self.variancia)
        
        return normalizacao * np.exp(expoente)
    
    def _densidade_exponencial(self, acao: np.ndarray) -> np.ndarray:
        """
        Densidade de estados exponencial para ações positivas.
        
        g(A) ∝ exp(-λA) para A ≥ 0
        
        Útil para modelar flutuações de grande amplitude.
        
        Args:
            acao: Valores de ação
            
        Returns:
            Densidade de estados
        """
        lambda_param = 1.0 / self.variancia
        
        # Garantir A ≥ 0
        acao_positiva = np.maximum(acao, 0)
        
        return lambda_param * np.exp(-lambda_param * acao_positiva)
    
    def _densidade_power_law(self, acao: np.ndarray) -> np.ndarray:
        """
        Densidade de estados com lei de potência (caudas pesadas).
        
        g(A) ∝ (1 + A/A₀)^{-α}
        
        Capta eventos extremos no mercado (crashes, pumps).
        
        Args:
            acao: Valores de ação
            
        Returns:
            Densidade de estados
        """
        alpha = DENSIDADE.expoente_power_law
        A0 = self.variancia  # Escala
        
        # Garantir valores positivos
        acao_positiva = np.maximum(acao - self.acao_minima, CONSTANTES.epsilon)
        
        # Normalização
        normalizacao = (alpha - 1) / A0
        
        return normalizacao * (1 + acao_positiva / A0) ** (-alpha)
    
    def densidade_condicional(
        self,
        acao: np.ndarray,
        preco_final: float
    ) -> np.ndarray:
        """
        Densidade de estados condicional g(A|b).
        
        Dado o preço final b, calcula a distribuição de ações possíveis.
        
        Args:
            acao: Valores de ação
            preco_final: Preço final observado
            
        Returns:
            Densidade de estados condicional
        """
        # A densidade condicional depende do preço final
        # Usamos uma correlação entre ação e afastamento do preço médio
        
        # Fator de correlação
        desvio_preco = np.abs(preco_final - 1.0)  # Assumindo preço normalizado
        
        # Modifica a ação mínima com base no desvio
        acao_minima_condicional = self.acao_minima + 0.5 * desvio_preco ** 2
        
        # Densidade modificada
        expoente = -((acao - acao_minima_condicional) ** 2) / (2 * self.variancia)
        normalizacao = 1.0 / (self.sigma * np.sqrt(2 * np.pi))
        
        return normalizacao * np.exp(expoente)
    
    def log_densidade(self, acao: np.ndarray) -> np.ndarray:
        """
        Logaritmo da densidade de estados.
        Útil para estabilidade numérica.
        
        Args:
            acao: Valores de ação
            
        Returns:
            Log da densidade de estados
        """
        densidade = self.calcular_densidade(acao)
        return np.log(densidade + CONSTANTES.epsilon)
    
    def calcular_omega(self, acao: float) -> float:
        """
        Calcula Ω(A) = número de microestados com ação A.
        
        Esta é a função de contagem de estados fundamenta da
        termodinâmica estatística aplicada ao espaço de ação.
        
        Args:
            acao: Valor da ação
            
        Returns:
            Número de microestados
        """
        # Ω(A) é proporcional a g(A) integrada sobre uma "célula"
        # No limite contínuo, Ω ≈ g(A) * δA
        
        delta_A = self.variancia / self.numero_pontos
        return self.calcular_densidade(np.array([acao]))[0] * delta_A


class DensidadeEstadosMercado(DensidadeEstados):
    """
    Extensão da densidade de estados para mercados financeiros.
    Incorpora volatilidade, volume e outros fatores de mercado.
    """
    
    def __init__(
        self,
        volatilidade_base: float = 0.02,
        volume_normalizado: float = 1.0,
        **kwargs
    ):
        """
        Inicializa densidade de estados de mercado.
        
        Args:
            volatilidade_base: Volatilidade diária base
            volume_normalizado: Volume relativo à média
            **kwargs: Argumentos para classe pai
        """
        super().__init__(**kwargs)
        
        self.volatilidade_base = volatilidade_base
        self.volume_normalizado = volume_normalizado
        
        # Ajustar variância com base na volatilidade
        self._ajustar_variancia()
    
    def _ajustar_variancia(self):
        """Ajusta variância com base em condições de mercado."""
        # Volatilidade maior → mais incerteza → variância maior
        fator_vol = 1.0 + 2.0 * (self.volatilidade_base - 0.02)
        
        # Volume alto → mais liquidez → variância menor
        fator_vol_adj = self.volume_normalizado ** (-0.5)
        
        self.variancia *= fator_vol * fator_vol_adj
        self.sigma = np.sqrt(self.variancia)
    
    def densidade_com_regime(
        self,
        acao: np.ndarray,
        regime: str = 'normal'
    ) -> np.ndarray:
        """
        Calcula densidade de estados para diferentes regimes de mercado.
        
        Args:
            acao: Valores de ação
            regime: 'normal', 'volatil', 'crash', 'rally'
            
        Returns:
            Densidade de estados
        """
        if regime == 'normal':
            return self.calcular_densidade(acao)
        
        elif regime == 'volatil':
            # Regime volátil: variância aumentada
            variancia_vol = self.variancia * 3.0
            expoente = -((acao - self.acao_minima) ** 2) / (2 * variancia_vol)
            sigma_vol = np.sqrt(variancia_vol)
            norm = 1.0 / (sigma_vol * np.sqrt(2 * np.pi))
            return norm * np.exp(expoente)
        
        elif regime == 'crash':
            # Crash: distribuição assimétrica negativa
            # Usamos Gaussiana assimétrica
            skew = -2.0  # Assimetria negativa
            z = (acao - self.acao_minima) / self.sigma
            phi = norm.pdf(z)
            Phi = norm.cdf(skew * z)
            return 2 * phi * Phi / self.sigma
        
        elif regime == 'rally':
            # Rally: distribuição assimétrica positiva
            skew = 2.0  # Assimetria positiva
            z = (acao - self.acao_minima) / self.sigma
            phi = norm.pdf(z)
            Phi = norm.cdf(skew * z)
            return 2 * phi * Phi / self.sigma
        
        return self.calcular_densidade(acao)
    
    def mistura_regimes(
        self,
        acao: np.ndarray,
        pesos: dict = None
    ) -> np.ndarray:
        """
        Calcula densidade como mistura de regimes.
        
        Args:
            acao: Valores de ação
            pesos: Dicionário com pesos para cada regime
            
        Returns:
            Densidade de estados como mistura
        """
        if pesos is None:
            pesos = {
                'normal': 0.7,
                'volatil': 0.2,
                'crash': 0.05,
                'rally': 0.05
            }
        
        densidade_total = np.zeros_like(acao)
        
        for regime, peso in pesos.items():
            densidade_total += peso * self.densidade_com_regime(acao, regime)
        
        return densidade_total


def calcular_funcao_particao(
    densidade_func: Callable,
    eta: float,
    limites: Tuple[float, float] = None
) -> float:
    """
    Calcula função de partição Z = ∫ g(A) e^{-ηA} dA.
    
    Esta é a normalização do propagador no espaço de ação.
    
    Args:
        densidade_func: Função que calcula g(A)
        eta: Multiplicador de Lagrange
        limites: Limites de integração (min, max)
        
    Returns:
        Função de partição Z
    """
    if limites is None:
        limites = (
            CONSTANTES.limite_inferior_integracao,
            CONSTANTES.limite_superior_integracao
        )
    
    def integrando(A):
        return densidade_func(np.array([A]))[0] * np.exp(-eta * A)
    
    resultado, erro = integrate.quad(integrando, limites[0], limites[1])
    
    return resultado


def calcular_acao_media(
    densidade_func: Callable,
    eta: float,
    limites: Tuple[float, float] = None
) -> float:
    """
    Calcula ação média <A> = ∫ A g(A) e^{-ηA} dA / Z.
    
    Args:
        densidade_func: Função g(A)
        eta: Multiplicador de Lagrange
        limites: Limites de integração
        
    Returns:
        Ação média
    """
    if limites is None:
        limites = (
            CONSTANTES.limite_inferior_integracao,
            CONSTANTES.limite_superior_integracao
        )
    
    Z = calcular_funcao_particao(densidade_func, eta, limites)
    
    if Z < CONSTANTES.epsilon:
        return 0.0
    
    def integrando(A):
        return A * densidade_func(np.array([A]))[0] * np.exp(-eta * A)
    
    resultado, erro = integrate.quad(integrando, limites[0], limites[1])
    
    return resultado / Z


if __name__ == "__main__":
    print("=== Teste do Módulo de Densidade de Estados ===\n")
    
    # Criar objeto
    densidade = DensidadeEstados(tipo='gaussiana', acao_minima=0.0, variancia=1.0)
    
    # Calcular para um range de ações
    acoes = np.linspace(-3, 5, 100)
    g_A = densidade.calcular_densidade(acoes)
    
    print(f"Tipo: {densidade.tipo}")
    print(f"Ação mínima: {densidade.acao_minima}")
    print(f"Variância: {densidade.variancia}")
    print(f"\nDensidade máxima: {np.max(g_A):.4f}")
    print(f"Integral (normalização): {np.trapz(g_A, acoes):.4f}")
    
    # Testar função de partição
    eta = 1.0
    Z = calcular_funcao_particao(densidade.calcular_densidade, eta)
    print(f"\nFunção de partição (η={eta}): Z = {Z:.4f}")
    
    # Ação média
    A_media = calcular_acao_media(densidade.calcular_densidade, eta)
    print(f"Ação média: <A> = {A_media:.4f}")
    
    # Testar densidade de mercado
    print("\n=== Densidade de Estados de Mercado ===")
    densidade_mercado = DensidadeEstadosMercado(
        volatilidade_base=0.03,
        volume_normalizado=1.5
    )
    
    for regime in ['normal', 'volatil', 'crash', 'rally']:
        g = densidade_mercado.densidade_com_regime(np.array([0.0]), regime)[0]
        print(f"  Regime {regime}: g(0) = {g:.4f}")
