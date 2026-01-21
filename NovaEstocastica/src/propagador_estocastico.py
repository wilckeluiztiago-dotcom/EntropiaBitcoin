# -*- coding: utf-8 -*-
"""
Módulo: propagador_estocastico.py
Descrição: Implementação do propagador de transição baseado em MaxEnt.
           Equação central: p(b|a) = ∫ dA g(A,b) exp(-ηA)
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, Callable, List
from scipy import integrate
from scipy.stats import norm
from scipy.interpolate import interp1d
import warnings

from .config import PARAMETROS, CONSTANTES
from .densidade_estados import DensidadeEstados, DensidadeEstadosMercado


class PropagadorEstocastico:
    """
    Implementa o propagador de transição p(b|a) baseado na teoria MaxEnt.
    
    O propagador é a probabilidade de transição do estado a para o estado b,
    calculado integrando sobre todos os caminhos possíveis no espaço de ação.
    
    Equação fundamental:
        p(b|a) = ∫ dA g(A,b) exp(-ηA)
    
    onde:
        - g(A,b) é a densidade de estados com ação A chegando em b
        - η é o multiplicador de Lagrange (inverso da temperatura de informação)
    """
    
    def __init__(
        self,
        eta: float = None,
        densidade_estados: DensidadeEstados = None,
        numero_pontos_acao: int = 200
    ):
        """
        Inicializa o propagador estocástico.
        
        Args:
            eta: Multiplicador de Lagrange (1/T_info)
            densidade_estados: Objeto para calcular g(A)
            numero_pontos_acao: Pontos para discretização da ação
        """
        self.eta = eta if eta is not None else PARAMETROS.eta_inicial
        self.densidade_estados = densidade_estados or DensidadeEstados()
        self.numero_pontos_acao = numero_pontos_acao
        
        # Limites de integração
        self.acao_min = CONSTANTES.limite_inferior_integracao
        self.acao_max = CONSTANTES.limite_superior_integracao
        
        # Cache para função de partição
        self._funcao_particao_cache = None
        
    def calcular_propagador(
        self,
        preco_inicial: float,
        preco_final: float,
        delta_t: float = 1.0
    ) -> float:
        """
        Calcula probabilidade de transição p(preco_final | preco_inicial).
        
        Args:
            preco_inicial: Preço inicial (estado a)
            preco_final: Preço final (estado b)
            delta_t: Intervalo de tempo
            
        Returns:
            Probabilidade de transição
        """
        # Calcular retorno log
        if preco_inicial <= 0 or preco_final <= 0:
            return 0.0
        
        retorno = np.log(preco_final / preco_inicial)
        
        # Ação associada a esta transição (energia cinética)
        acao_transicao = self._calcular_acao_transicao(retorno, delta_t)
        
        # Integrar sobre o espaço de ação
        propagador = self._integrar_propagador(acao_transicao)
        
        return propagador
    
    def _calcular_acao_transicao(
        self,
        retorno: float,
        delta_t: float
    ) -> float:
        """
        Calcula ação associada a uma transição de preço.
        
        A ação no contexto de mercado inclui:
        1. Termo cinético: (1/2) * (dr/dt)²
        2. Termo potencial: pode incluir tendência e volatilidade
        
        Args:
            retorno: Retorno logarítmico
            delta_t: Intervalo de tempo
            
        Returns:
            Ação da transição
        """
        # Velocidade do retorno
        velocidade = retorno / delta_t
        
        # Ação cinética (simplificada)
        acao = 0.5 * velocidade ** 2 * delta_t
        
        return acao
    
    def _integrar_propagador(self, acao_alvo: float) -> float:
        """
        Integra o propagador sobre o espaço de ação.
        
        p(b|a) = ∫ g(A) exp(-ηA) dA
        
        A densidade g(A) é centrada na ação clássica da transição.
        
        Args:
            acao_alvo: Ação associada à transição específica
            
        Returns:
            Valor do propagador
        """
        # Modificar densidade de estados para centrar na ação alvo
        densidade_temp = DensidadeEstados(
            tipo=self.densidade_estados.tipo,
            acao_minima=acao_alvo,
            variancia=self.densidade_estados.variancia
        )
        
        # Definir integrando
        def integrando(A):
            g_A = densidade_temp.calcular_densidade(np.array([A]))[0]
            return g_A * np.exp(-self.eta * A)
        
        # Limites de integração adaptativos
        # Centralizado em torno de acao_alvo
        sigma = np.sqrt(self.densidade_estados.variancia)
        limite_inf = max(self.acao_min, acao_alvo - 5 * sigma)
        limite_sup = min(self.acao_max, acao_alvo + 5 * sigma)
        
        try:
            resultado, erro = integrate.quad(
                integrando,
                limite_inf,
                limite_sup,
                limit=100
            )
        except Exception:
            resultado = 0.0
        
        # Normalização (função de partição)
        Z = self._calcular_funcao_particao()
        
        if Z > CONSTANTES.epsilon:
            return resultado / Z
        
        return resultado
    
    def _calcular_funcao_particao(self) -> float:
        """
        Calcula função de partição Z para normalização.
        
        Z = ∫ g(A) exp(-ηA) dA
        
        Returns:
            Função de partição
        """
        if self._funcao_particao_cache is not None:
            return self._funcao_particao_cache
        
        def integrando(A):
            g_A = self.densidade_estados.calcular_densidade(np.array([A]))[0]
            return g_A * np.exp(-self.eta * A)
        
        resultado, erro = integrate.quad(
            integrando,
            self.acao_min,
            self.acao_max,
            limit=100
        )
        
        self._funcao_particao_cache = resultado
        return resultado
    
    def distribuicao_precos_futuros(
        self,
        preco_inicial: float,
        precos_possiveis: np.ndarray,
        delta_t: float = 1.0
    ) -> np.ndarray:
        """
        Calcula distribuição de preços futuros.
        
        Args:
            preco_inicial: Preço atual
            precos_possiveis: Array de preços para avaliar
            delta_t: Horizonte de tempo
            
        Returns:
            Array de probabilidades
        """
        probabilidades = np.zeros(len(precos_possiveis))
        
        for i, preco in enumerate(precos_possiveis):
            probabilidades[i] = self.calcular_propagador(
                preco_inicial,
                preco,
                delta_t
            )
        
        # Normalizar
        soma = np.sum(probabilidades)
        if soma > CONSTANTES.epsilon:
            probabilidades /= soma
        
        return probabilidades
    
    def evoluir_distribuicao(
        self,
        distribuicao_inicial: np.ndarray,
        precos: np.ndarray,
        passos: int = 1
    ) -> np.ndarray:
        """
        Evolui distribuição de probabilidade no tempo.
        
        Args:
            distribuicao_inicial: Distribuição inicial p(x,0)
            precos: Grid de preços
            passos: Número de passos temporais
            
        Returns:
            Distribuição final p(x,t)
        """
        distribuicao_atual = distribuicao_inicial.copy()
        n = len(precos)
        
        for _ in range(passos):
            nova_distribuicao = np.zeros(n)
            
            # Convolução com propagador
            for j in range(n):
                for i in range(n):
                    prop = self.calcular_propagador(precos[i], precos[j])
                    nova_distribuicao[j] += distribuicao_atual[i] * prop
            
            # Normalizar
            soma = np.sum(nova_distribuicao)
            if soma > CONSTANTES.epsilon:
                nova_distribuicao /= soma
            
            distribuicao_atual = nova_distribuicao
        
        return distribuicao_atual
    
    def atualizar_eta(self, novo_eta: float):
        """
        Atualiza o multiplicador de Lagrange η.
        
        Args:
            novo_eta: Novo valor de η
        """
        self.eta = novo_eta
        self._funcao_particao_cache = None  # Invalida cache


class PropagadorWiener(PropagadorEstocastico):
    """
    Propagador de Wiener (movimento Browniano).
    Limite difusivo da teoria MaxEnt.
    """
    
    def __init__(
        self,
        volatilidade: float = 0.02,
        deriva: float = 0.0,
        **kwargs
    ):
        """
        Inicializa propagador de Wiener.
        
        Args:
            volatilidade: Volatilidade (σ)
            deriva: Drift (μ)
            **kwargs: Argumentos para classe pai
        """
        super().__init__(**kwargs)
        
        self.volatilidade = volatilidade
        self.deriva = deriva
    
    def calcular_propagador(
        self,
        preco_inicial: float,
        preco_final: float,
        delta_t: float = 1.0
    ) -> float:
        """
        Propagador de Wiener para movimento Browniano geométrico.
        
        p(S_f | S_i) = (1/(S_f σ √(2πt))) exp(-(ln(S_f/S_i) - μt)²/(2σ²t))
        
        Args:
            preco_inicial: Preço inicial
            preco_final: Preço final
            delta_t: Intervalo de tempo
            
        Returns:
            Probabilidade de transição
        """
        if preco_inicial <= 0 or preco_final <= 0:
            return 0.0
        
        sigma_t = self.volatilidade * np.sqrt(delta_t)
        mu_t = (self.deriva - 0.5 * self.volatilidade ** 2) * delta_t
        
        log_ratio = np.log(preco_final / preco_inicial)
        
        # Distribuição log-normal
        z = (log_ratio - mu_t) / sigma_t
        
        return norm.pdf(z) / (preco_final * sigma_t)
    
    def gerar_trajetoria(
        self,
        preco_inicial: float,
        n_passos: int,
        delta_t: float = 1.0
    ) -> np.ndarray:
        """
        Gera trajetória de preço via movimento Browniano.
        
        Args:
            preco_inicial: Preço inicial
            n_passos: Número de passos
            delta_t: Intervalo de tempo
            
        Returns:
            Array com trajetória de preço
        """
        dt = delta_t
        mu_adj = (self.deriva - 0.5 * self.volatilidade ** 2) * dt
        sigma_adj = self.volatilidade * np.sqrt(dt)
        
        # Gerar incrementos log-normais
        ruido = np.random.normal(0, 1, n_passos)
        log_retornos = mu_adj + sigma_adj * ruido
        
        # Construir trajetória
        log_precos = np.cumsum(np.concatenate([[np.log(preco_inicial)], log_retornos]))
        
        return np.exp(log_precos)


class PropagadorMaxEnt(PropagadorEstocastico):
    """
    Propagador completo MaxEnt com correções de desvios.
    Implementa extensões além do regime difusivo.
    """
    
    def __init__(
        self,
        permitir_saltos: bool = True,
        intensidade_salto: float = 0.01,
        tamanho_medio_salto: float = 0.05,
        **kwargs
    ):
        """
        Inicializa propagador MaxEnt completo.
        
        Args:
            permitir_saltos: Se True, inclui processo de salto
            intensidade_salto: Probabilidade de salto por unidade de tempo
            tamanho_medio_salto: Tamanho médio do salto
            **kwargs: Argumentos para classe pai
        """
        super().__init__(**kwargs)
        
        self.permitir_saltos = permitir_saltos
        self.intensidade_salto = intensidade_salto
        self.tamanho_medio_salto = tamanho_medio_salto
    
    def calcular_propagador(
        self,
        preco_inicial: float,
        preco_final: float,
        delta_t: float = 1.0
    ) -> float:
        """
        Propagador MaxEnt com componente de salto.
        
        p(b|a) = (1-λΔt) p_diffusivo + λΔt p_salto
        
        Args:
            preco_inicial: Preço inicial
            preco_final: Preço final
            delta_t: Intervalo de tempo
            
        Returns:
            Probabilidade de transição
        """
        # Componente difusivo (padrão)
        p_difusivo = super().calcular_propagador(
            preco_inicial,
            preco_final,
            delta_t
        )
        
        if not self.permitir_saltos:
            return p_difusivo
        
        # Componente de salto
        prob_sem_salto = np.exp(-self.intensidade_salto * delta_t)
        
        # Distribuição do salto
        log_jump = np.log(preco_final / preco_inicial)
        p_salto = norm.pdf(
            log_jump,
            loc=0,
            scale=self.tamanho_medio_salto
        )
        
        # Combinar
        return prob_sem_salto * p_difusivo + (1 - prob_sem_salto) * p_salto
    
    def gerar_trajetoria(
        self,
        preco_inicial: float,
        n_passos: int,
        delta_t: float = 1.0,
        volatilidade: float = 0.02
    ) -> np.ndarray:
        """
        Gera trajetória com componente de salto.
        
        Args:
            preco_inicial: Preço inicial
            n_passos: Número de passos
            delta_t: Intervalo de tempo
            volatilidade: Volatilidade base
            
        Returns:
            Trajetória de preço
        """
        precos = np.zeros(n_passos + 1)
        precos[0] = preco_inicial
        
        for t in range(n_passos):
            # Componente difusivo
            retorno_difusivo = np.random.normal(0, volatilidade * np.sqrt(delta_t))
            
            # Verificar se há salto
            if self.permitir_saltos and np.random.random() < self.intensidade_salto * delta_t:
                # Adicionar salto
                retorno_salto = np.random.normal(0, self.tamanho_medio_salto)
                retorno_total = retorno_difusivo + retorno_salto
            else:
                retorno_total = retorno_difusivo
            
            precos[t + 1] = precos[t] * np.exp(retorno_total)
        
        return precos


def criar_propagador(tipo: str = 'maxent', **kwargs) -> PropagadorEstocastico:
    """
    Factory function para criar propagadores.
    
    Args:
        tipo: 'maxent', 'wiener', 'maxent_saltos'
        **kwargs: Argumentos específicos
        
    Returns:
        Instância do propagador
    """
    if tipo == 'wiener':
        return PropagadorWiener(**kwargs)
    elif tipo == 'maxent_saltos':
        return PropagadorMaxEnt(permitir_saltos=True, **kwargs)
    else:
        return PropagadorMaxEnt(permitir_saltos=False, **kwargs)


if __name__ == "__main__":
    print("=== Teste do Módulo Propagador Estocástico ===\n")
    
    # Criar propagadores
    prop_wiener = PropagadorWiener(volatilidade=0.02)
    prop_maxent = PropagadorMaxEnt(permitir_saltos=True)
    
    # Teste de probabilidade de transição
    preco_i = 50000.0
    preco_f = 51000.0
    
    print("Probabilidade de transição (50000 -> 51000):")
    print(f"  Wiener:  {prop_wiener.calcular_propagador(preco_i, preco_f):.6e}")
    print(f"  MaxEnt:  {prop_maxent.calcular_propagador(preco_i, preco_f):.6e}")
    
    # Gerar trajetórias
    print("\nGerando trajetórias de preço...")
    np.random.seed(42)
    
    traj_wiener = prop_wiener.gerar_trajetoria(preco_i, 30)
    traj_maxent = prop_maxent.gerar_trajetoria(preco_i, 30)
    
    print(f"  Wiener:  {traj_wiener[0]:.2f} -> {traj_wiener[-1]:.2f}")
    print(f"  MaxEnt:  {traj_maxent[0]:.2f} -> {traj_maxent[-1]:.2f}")
    
    # Distribuição de preços futuros
    print("\nDistribuição de preços futuros:")
    precos_grid = np.linspace(45000, 55000, 21)
    dist = prop_maxent.distribuicao_precos_futuros(preco_i, precos_grid)
    
    idx_max = np.argmax(dist)
    print(f"  Preço mais provável: {precos_grid[idx_max]:.2f}")
    print(f"  Probabilidade: {dist[idx_max]:.4f}")
