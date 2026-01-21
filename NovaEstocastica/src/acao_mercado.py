# -*- coding: utf-8 -*-
"""
Módulo: acao_mercado.py
Descrição: Função de ação de mercado adaptada para o Bitcoin.
           Define o "custo" de uma trajetória de preço no espaço de ação.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, Callable, List
from scipy import integrate

from .config import PARAMETROS, CONSTANTES


class AcaoMercado:
    """
    Calcula a ação de mercado para trajetórias de preço.
    
    A ação é definida como uma integral de linha no espaço de preços:
        A = ∫ L(P, dP/dt, t) dt
    
    onde L é a Lagrangiana do mercado, análoga à mecânica clássica:
        L = T - V = (1/2)(dln P/dt)² - V(P,t)
    
    O termo cinético T captura a "inércia" do mercado.
    O termo potencial V pode incluir tendências e níveis de suporte/resistência.
    """
    
    def __init__(
        self,
        peso_cinetico: float = None,
        peso_volatilidade: float = None,
        peso_volume: float = None
    ):
        """
        Inicializa calculador de ação de mercado.
        
        Args:
            peso_cinetico: Peso do termo cinético
            peso_volatilidade: Peso do termo de volatilidade
            peso_volume: Peso do termo de volume
        """
        self.peso_cinetico = peso_cinetico or PARAMETROS.peso_variacao_preco
        self.peso_volatilidade = peso_volatilidade or PARAMETROS.peso_volatilidade
        self.peso_volume = peso_volume or PARAMETROS.peso_volume
        
    def calcular_acao_trajetoria(
        self,
        precos: np.ndarray,
        volumes: np.ndarray = None,
        delta_t: float = 1.0
    ) -> float:
        """
        Calcula ação total para uma trajetória de preço.
        
        A = Σ L(t_i) Δt
        
        Args:
            precos: Array de preços históricos
            volumes: Array de volumes (opcional)
            delta_t: Intervalo de tempo
            
        Returns:
            Ação total da trajetória
        """
        n = len(precos)
        if n < 2:
            return 0.0
        
        # Retornos logarítmicos
        retornos = np.diff(np.log(precos))
        
        # Velocidade (derivada do log-preço)
        velocidades = retornos / delta_t
        
        # Termo cinético: (1/2) * v²
        energia_cinetica = 0.5 * self.peso_cinetico * np.sum(velocidades ** 2) * delta_t
        
        # Termo de volatilidade local
        volatilidade_local = np.abs(retornos)
        termo_volatilidade = self.peso_volatilidade * np.sum(volatilidade_local ** 2) * delta_t
        
        # Termo de volume (se disponível)
        termo_volume = 0.0
        if volumes is not None and len(volumes) == n:
            # Volume normalizado
            volume_medio = np.mean(volumes)
            volumes_norm = volumes / volume_medio
            
            # Ação proporcional ao inverso do volume (baixa liquidez = maior ação)
            termo_volume = self.peso_volume * np.sum(1.0 / (volumes_norm[:-1] + 0.1)) * delta_t
        
        # Ação total
        acao_total = energia_cinetica + termo_volatilidade + termo_volume
        
        return acao_total
    
    def calcular_lagrangiana(
        self,
        preco: float,
        velocidade: float,
        volatilidade: float = 0.02,
        volume_norm: float = 1.0
    ) -> float:
        """
        Calcula Lagrangiana instantânea L(P, dP/dt, t).
        
        L = T - V = (1/2)(v²/σ²) - V(P)
        
        Args:
            preco: Preço atual
            velocidade: d(ln P)/dt
            volatilidade: Volatilidade local
            volume_norm: Volume normalizado
            
        Returns:
            Valor da Lagrangiana
        """
        # Termo cinético normalizado pela volatilidade
        if volatilidade > CONSTANTES.epsilon:
            T = 0.5 * self.peso_cinetico * (velocidade / volatilidade) ** 2
        else:
            T = 0.5 * self.peso_cinetico * velocidade ** 2
        
        # Termo potencial (pode incluir tendência, suporte/resistência)
        V = self._potencial_mercado(preco, volume_norm)
        
        return T - V
    
    def _potencial_mercado(
        self,
        preco: float,
        volume_norm: float = 1.0
    ) -> float:
        """
        Define potencial de mercado V(P).
        
        Pode modelar:
        - Níveis de suporte e resistência
        - Tendência de reversão à média
        - Impacto de liquidez
        
        Args:
            preco: Preço atual
            volume_norm: Volume normalizado
            
        Returns:
            Valor do potencial
        """
        # Potencial de liquidez: maior custo para baixa liquidez
        potencial_liquidez = self.peso_volume / (volume_norm + 0.1)
        
        return potencial_liquidez
    
    def calcular_acao_classica(
        self,
        preco_inicial: float,
        preco_final: float,
        delta_t: float = 1.0,
        volatilidade: float = 0.02
    ) -> float:
        """
        Calcula ação clássica para transição direta.
        
        A ação clássica é o mínimo da integral de ação para uma trajetória reta.
        
        A_min = (1/2) * (ln(P_f/P_i))² / (σ² Δt)
        
        Args:
            preco_inicial: Preço inicial
            preco_final: Preço final
            delta_t: Intervalo de tempo
            volatilidade: Volatilidade
            
        Returns:
            Ação clássica
        """
        if preco_inicial <= 0 or preco_final <= 0:
            return float('inf')
        
        retorno = np.log(preco_final / preco_inicial)
        
        # Ação clássica (trajetória geodésica)
        acao = 0.5 * retorno ** 2 / (volatilidade ** 2 * delta_t)
        
        return acao
    
    def calcular_acao_instantanea(
        self,
        retorno: float,
        volatilidade: float = 0.02
    ) -> float:
        """
        Calcula ação instantânea para um retorno.
        
        Args:
            retorno: Retorno logarítmico
            volatilidade: Volatilidade
            
        Returns:
            Ação instantânea
        """
        # Ação como desvio padronizado ao quadrado
        z = retorno / volatilidade
        return 0.5 * z ** 2


class AcaoMercadoAdaptativa(AcaoMercado):
    """
    Ação de mercado com parâmetros adaptativos baseados em
    condições de mercado observadas.
    """
    
    def __init__(
        self,
        janela_adaptacao: int = 21,
        **kwargs
    ):
        """
        Inicializa ação de mercado adaptativa.
        
        Args:
            janela_adaptacao: Janela para adaptação de parâmetros
            **kwargs: Argumentos para classe pai
        """
        super().__init__(**kwargs)
        
        self.janela_adaptacao = janela_adaptacao
        self.historico_volatilidade = []
        self.historico_volume = []
        
    def adaptar_parametros(
        self,
        retornos: np.ndarray,
        volumes: np.ndarray = None
    ):
        """
        Adapta parâmetros com base em dados históricos.
        
        Args:
            retornos: Retornos recentes
            volumes: Volumes recentes
        """
        # Volatilidade realizada
        if len(retornos) >= 5:
            vol_realizada = np.std(retornos[-self.janela_adaptacao:])
            self.historico_volatilidade.append(vol_realizada)
            
            # Ajustar peso cinético
            # Maior volatilidade → menor peso (ações menores para mesmos movimentos)
            vol_media = np.mean(self.historico_volatilidade[-self.janela_adaptacao:])
            self.peso_cinetico = PARAMETROS.peso_variacao_preco / (1 + 10 * vol_media)
        
        # Ajustar peso de volume
        if volumes is not None and len(volumes) >= 5:
            vol_medio = np.mean(volumes[-self.janela_adaptacao:])
            self.historico_volume.append(vol_medio)
    
    def calcular_acao_com_memoria(
        self,
        precos: np.ndarray,
        volumes: np.ndarray = None
    ) -> np.ndarray:
        """
        Calcula ação ao longo do tempo com memória adaptativa.
        
        Args:
            precos: Série de preços
            volumes: Série de volumes
            
        Returns:
            Série de ações
        """
        n = len(precos)
        acoes = np.zeros(n)
        
        retornos = np.diff(np.log(precos))
        
        for t in range(1, n):
            # Atualizar parâmetros
            if t >= self.janela_adaptacao:
                self.adaptar_parametros(
                    retornos[:t],
                    volumes[:t] if volumes is not None else None
                )
            
            # Calcular ação instantânea
            vol_local = np.std(retornos[max(0, t-self.janela_adaptacao):t]) if t > 1 else 0.02
            acoes[t] = self.calcular_acao_instantanea(retornos[t-1], vol_local)
        
        return acoes


class AcaoLivre:
    """
    Calcula a "Ação Livre" do sistema, análoga à Energia Livre
    na termodinâmica estatística.
    
    F = <A> - T_info * S
    
    onde:
        <A> = ação média
        T_info = temperatura de informação
        S = entropia
    """
    
    def __init__(self, acao_mercado: AcaoMercado = None):
        """
        Inicializa calculador de ação livre.
        
        Args:
            acao_mercado: Objeto para cálculo de ação
        """
        self.acao_mercado = acao_mercado or AcaoMercado()
    
    def calcular_acao_livre(
        self,
        acao_media: float,
        entropia: float,
        temperatura_info: float
    ) -> float:
        """
        Calcula ação livre F = <A> - T*S.
        
        Args:
            acao_media: Ação média do ensemble
            entropia: Entropia do sistema
            temperatura_info: Temperatura de informação
            
        Returns:
            Ação livre
        """
        return acao_media - temperatura_info * entropia
    
    def calcular_acao_livre_serie(
        self,
        precos: np.ndarray,
        entropias: np.ndarray,
        temperaturas: np.ndarray,
        volumes: np.ndarray = None
    ) -> np.ndarray:
        """
        Calcula série temporal de ação livre.
        
        Args:
            precos: Série de preços
            entropias: Série de entropias
            temperaturas: Série de temperaturas de informação
            volumes: Série de volumes
            
        Returns:
            Série de ação livre
        """
        n = len(precos)
        acoes_livres = np.zeros(n)
        
        # Calcular ações
        acao_serie = self.acao_mercado.calcular_acao_com_memoria(
            precos, volumes
        ) if hasattr(self.acao_mercado, 'calcular_acao_com_memoria') else np.zeros(n)
        
        for t in range(n):
            acoes_livres[t] = self.calcular_acao_livre(
                acao_serie[t],
                entropias[t] if t < len(entropias) else entropias[-1],
                temperaturas[t] if t < len(temperaturas) else temperaturas[-1]
            )
        
        return acoes_livres


def calcular_hamiltoniana_mercado(
    preco: float,
    momento: float,
    volatilidade: float = 0.02
) -> float:
    """
    Calcula Hamiltoniana do mercado H(P, π).
    
    H = π²/(2) + V(P)
    
    O momento conjugado π é relacionado à velocidade do preço.
    
    Args:
        preco: Preço
        momento: Momento conjugado
        volatilidade: Volatilidade
        
    Returns:
        Valor da Hamiltoniana
    """
    # Energia cinética
    T = 0.5 * momento ** 2
    
    # Potencial (simples para este exemplo)
    V = 0.0
    
    return T + V


if __name__ == "__main__":
    print("=== Teste do Módulo de Ação de Mercado ===\n")
    
    # Criar dados de teste
    np.random.seed(42)
    n = 100
    preco_inicial = 50000.0
    retornos = np.random.normal(0.001, 0.02, n - 1)
    precos = preco_inicial * np.exp(np.cumsum(np.concatenate([[0], retornos])))
    volumes = 1e9 * np.abs(np.random.lognormal(0, 0.5, n))
    
    # Calcular ação
    acao = AcaoMercado()
    
    print("Ação de trajetória completa:")
    acao_total = acao.calcular_acao_trajetoria(precos, volumes)
    print(f"  Ação total: {acao_total:.4f}")
    
    print("\nAção clássica (transição direta):")
    acao_classica = acao.calcular_acao_classica(precos[0], precos[-1])
    print(f"  Ação clássica: {acao_classica:.4f}")
    
    print("\nAção adaptativa:")
    acao_adapt = AcaoMercadoAdaptativa()
    acoes = acao_adapt.calcular_acao_com_memoria(precos, volumes)
    print(f"  Ação média: {np.mean(acoes):.4f}")
    print(f"  Ação máxima: {np.max(acoes):.4f}")
    
    print("\nAção Livre:")
    acao_livre = AcaoLivre(acao)
    entropias = np.ones(n) * 2.5
    temperaturas = np.ones(n) * 0.5
    F = acao_livre.calcular_acao_livre(acao_total / n, 2.5, 0.5)
    print(f"  F = {F:.4f}")
