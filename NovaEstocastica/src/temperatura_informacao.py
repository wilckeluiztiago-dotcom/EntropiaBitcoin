# -*- coding: utf-8 -*-
"""
Módulo: temperatura_informacao.py
Descrição: Cálculo da temperatura de informação dinâmica T_info = 1/η.
           Representa a "incerteza" do mercado baseada na teoria MaxEnt.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, List
from scipy import stats

from .config import PARAMETROS, CONSTANTES
from .entropia_shannon import CalculadorEntropia, calcular_temperatura_informacao


class TemperaturaInformacao:
    """
    Calcula a temperatura de informação do mercado.
    
    A temperatura de informação T_info = 1/η é uma medida da
    "incerteza efetiva" do sistema. No contexto do mercado:
    
    - Alta T_info: mercado imprevisível, alta entropia
    - Baixa T_info: mercado mais determinístico
    
    Esta temperatura governa a largura da distribuição de preços futuros.
    """
    
    def __init__(
        self,
        janela: int = None,
        fator_escala: float = None
    ):
        """
        Inicializa calculador de temperatura de informação.
        
        Args:
            janela: Janela para cálculo de volatilidade
            fator_escala: Fator de escala para η
        """
        self.janela = janela or PARAMETROS.janela_volatilidade
        self.fator_escala = fator_escala or PARAMETROS.fator_escala_eta
        self.calculador_entropia = CalculadorEntropia()
        
    def calcular_temperatura_volatilidade(
        self,
        retornos: np.ndarray
    ) -> float:
        """
        Calcula temperatura baseada na volatilidade.
        
        T_info ∝ σ² (volatilidade ao quadrado)
        
        Args:
            retornos: Array de retornos
            
        Returns:
            Temperatura de informação
        """
        if len(retornos) < 2:
            return PARAMETROS.eta_inicial
        
        # Volatilidade (variância)
        variancia = np.var(retornos)
        
        # Temperatura proporcional à variância
        # Normalizada pelo fator de escala
        temperatura = variancia * self.fator_escala
        
        return max(temperatura, CONSTANTES.epsilon)
    
    def calcular_temperatura_entropia(
        self,
        retornos: np.ndarray
    ) -> float:
        """
        Calcula temperatura baseada na entropia da distribuição.
        
        T_info = f(H) onde H é a entropia de Shannon
        
        Args:
            retornos: Array de retornos
            
        Returns:
            Temperatura de informação
        """
        if len(retornos) < 10:
            return PARAMETROS.eta_inicial
        
        # Calcular entropia
        entropia = self.calculador_entropia.entropia_shannon(retornos)
        
        # Temperatura a partir da entropia
        temperatura = calcular_temperatura_informacao(entropia)
        
        return temperatura
    
    def calcular_eta_lagrange(
        self,
        retornos: np.ndarray,
        metodo: str = 'hibrido'
    ) -> float:
        """
        Calcula multiplicador de Lagrange η = 1/T_info.
        
        Args:
            retornos: Array de retornos
            metodo: 'volatilidade', 'entropia', ou 'hibrido'
            
        Returns:
            Multiplicador de Lagrange η
        """
        if metodo == 'volatilidade':
            temp = self.calcular_temperatura_volatilidade(retornos)
        elif metodo == 'entropia':
            temp = self.calcular_temperatura_entropia(retornos)
        else:
            # Híbrido: média geométrica
            temp_vol = self.calcular_temperatura_volatilidade(retornos)
            temp_ent = self.calcular_temperatura_entropia(retornos)
            temp = np.sqrt(temp_vol * temp_ent)
        
        # η = 1/T
        eta = 1.0 / (temp + CONSTANTES.epsilon)
        
        return eta
    
    def serie_temperatura(
        self,
        retornos: np.ndarray,
        metodo: str = 'hibrido'
    ) -> np.ndarray:
        """
        Calcula série temporal de temperatura de informação.
        
        Args:
            retornos: Série de retornos
            metodo: Método de cálculo
            
        Returns:
            Série de temperaturas
        """
        n = len(retornos)
        temperaturas = np.zeros(n)
        
        for t in range(self.janela, n):
            retornos_janela = retornos[t - self.janela:t]
            
            if metodo == 'volatilidade':
                temperaturas[t] = self.calcular_temperatura_volatilidade(retornos_janela)
            elif metodo == 'entropia':
                temperaturas[t] = self.calcular_temperatura_entropia(retornos_janela)
            else:
                temp_vol = self.calcular_temperatura_volatilidade(retornos_janela)
                temp_ent = self.calcular_temperatura_entropia(retornos_janela)
                temperaturas[t] = np.sqrt(temp_vol * temp_ent)
        
        # Preencher início
        temperaturas[:self.janela] = temperaturas[self.janela] if self.janela < n else 0.1
        
        return temperaturas
    
    def serie_eta(
        self,
        retornos: np.ndarray,
        metodo: str = 'hibrido'
    ) -> np.ndarray:
        """
        Calcula série temporal de η = 1/T_info.
        
        Args:
            retornos: Série de retornos
            metodo: Método de cálculo
            
        Returns:
            Série de η
        """
        temperaturas = self.serie_temperatura(retornos, metodo)
        return 1.0 / (temperaturas + CONSTANTES.epsilon)


class TemperaturaInformacaoDinamica(TemperaturaInformacao):
    """
    Temperatura de informação dinâmica que incorpora
    múltiplos fatores de mercado.
    """
    
    def __init__(
        self,
        peso_volatilidade: float = 0.5,
        peso_volume: float = 0.3,
        peso_momentum: float = 0.2,
        **kwargs
    ):
        """
        Inicializa temperatura dinâmica.
        
        Args:
            peso_volatilidade: Peso da volatilidade
            peso_volume: Peso do volume
            peso_momentum: Peso do momentum
            **kwargs: Argumentos para classe pai
        """
        super().__init__(**kwargs)
        
        self.peso_volatilidade = peso_volatilidade
        self.peso_volume = peso_volume
        self.peso_momentum = peso_momentum
    
    def calcular_temperatura_multivariate(
        self,
        retornos: np.ndarray,
        volumes: np.ndarray = None,
        precos: np.ndarray = None
    ) -> float:
        """
        Calcula temperatura combinando múltiplos fatores.
        
        T = w_vol * T_vol + w_vol_norm * T_vol_norm + w_mom * T_mom
        
        Args:
            retornos: Retornos recentes
            volumes: Volumes recentes
            precos: Preços recentes
            
        Returns:
            Temperatura combinada
        """
        componentes = []
        pesos_ativos = []
        
        # Componente de volatilidade
        temp_vol = self.calcular_temperatura_volatilidade(retornos)
        componentes.append(temp_vol)
        pesos_ativos.append(self.peso_volatilidade)
        
        # Componente de volume (se disponível)
        if volumes is not None and len(volumes) >= 5:
            # Volume normalizado indica liquidez
            # Alto volume → menor temperatura (mercado mais "ordenado")
            vol_norm = volumes / np.mean(volumes)
            vol_recente = np.mean(vol_norm[-self.janela:])
            temp_volume = 1.0 / (vol_recente + 0.1) * temp_vol
            componentes.append(temp_volume)
            pesos_ativos.append(self.peso_volume)
        
        # Componente de momentum (se preços disponíveis)
        if precos is not None and len(precos) >= self.janela:
            # Momentum: tendência recente aumenta incerteza
            retorno_periodo = np.log(precos[-1] / precos[-self.janela])
            temp_momentum = np.abs(retorno_periodo) * temp_vol * 5
            componentes.append(temp_momentum)
            pesos_ativos.append(self.peso_momentum)
        
        # Normalizar pesos
        soma_pesos = sum(pesos_ativos)
        pesos_norm = [p / soma_pesos for p in pesos_ativos]
        
        # Temperatura final
        temperatura = sum(c * p for c, p in zip(componentes, pesos_norm))
        
        return temperatura
    
    def serie_temperatura_dinamica(
        self,
        retornos: np.ndarray,
        volumes: np.ndarray = None,
        precos: np.ndarray = None
    ) -> np.ndarray:
        """
        Calcula série temporal de temperatura dinâmica.
        
        Args:
            retornos: Série de retornos
            volumes: Série de volumes
            precos: Série de preços
            
        Returns:
            Série de temperaturas
        """
        n = len(retornos)
        temperaturas = np.zeros(n)
        
        for t in range(self.janela, n):
            ret_jan = retornos[t - self.janela:t]
            vol_jan = volumes[t - self.janela:t] if volumes is not None else None
            preco_jan = precos[t - self.janela:t + 1] if precos is not None else None
            
            temperaturas[t] = self.calcular_temperatura_multivariate(
                ret_jan, vol_jan, preco_jan
            )
        
        # Preencher início
        if self.janela < n:
            temperaturas[:self.janela] = temperaturas[self.janela]
        
        return temperaturas


class RegimeTemperatura:
    """
    Classifica regimes de mercado baseado na temperatura de informação.
    """
    
    def __init__(
        self,
        limiar_quente: float = 0.7,
        limiar_frio: float = 0.3
    ):
        """
        Inicializa classificador de regimes.
        
        Args:
            limiar_quente: Percentil para regime "quente"
            limiar_frio: Percentil para regime "frio"
        """
        self.limiar_quente = limiar_quente
        self.limiar_frio = limiar_frio
        
    def classificar_regime(
        self,
        temperatura_atual: float,
        historico_temperaturas: np.ndarray
    ) -> str:
        """
        Classifica o regime atual de temperatura.
        
        Args:
            temperatura_atual: Temperatura atual
            historico_temperaturas: Histórico de temperaturas
            
        Returns:
            'quente', 'morno', ou 'frio'
        """
        if len(historico_temperaturas) < 10:
            return 'morno'
        
        # Calcular percentis
        p_quente = np.percentile(historico_temperaturas, self.limiar_quente * 100)
        p_frio = np.percentile(historico_temperaturas, self.limiar_frio * 100)
        
        if temperatura_atual >= p_quente:
            return 'quente'
        elif temperatura_atual <= p_frio:
            return 'frio'
        else:
            return 'morno'
    
    def serie_regimes(
        self,
        temperaturas: np.ndarray,
        janela_historico: int = 50
    ) -> List[str]:
        """
        Classifica regime para cada ponto no tempo.
        
        Args:
            temperaturas: Série de temperaturas
            janela_historico: Janela para histórico
            
        Returns:
            Lista de regimes
        """
        n = len(temperaturas)
        regimes = ['morno'] * n
        
        for t in range(janela_historico, n):
            historico = temperaturas[:t]
            regimes[t] = self.classificar_regime(temperaturas[t], historico)
        
        return regimes


def calcular_capacidade_termica_informacional(
    temperaturas: np.ndarray,
    entropias: np.ndarray
) -> np.ndarray:
    """
    Calcula "capacidade térmica" informacional: C = T * dS/dT.
    
    Esta é uma medida de quão sensível a entropia é às mudanças
    na temperatura de informação.
    
    Args:
        temperaturas: Série de temperaturas
        entropias: Série de entropias
        
    Returns:
        Série de capacidades térmicas
    """
    n = len(temperaturas)
    capacidades = np.zeros(n)
    
    for t in range(1, n - 1):
        dT = temperaturas[t + 1] - temperaturas[t - 1]
        dS = entropias[t + 1] - entropias[t - 1]
        
        if abs(dT) > CONSTANTES.epsilon:
            capacidades[t] = temperaturas[t] * dS / dT
    
    # Suavizar
    capacidades[0] = capacidades[1]
    capacidades[-1] = capacidades[-2]
    
    return capacidades


if __name__ == "__main__":
    print("=== Teste do Módulo de Temperatura de Informação ===\n")
    
    # Gerar dados de teste
    np.random.seed(42)
    n = 200
    
    # Simular retornos com mudança de regime
    retornos = np.concatenate([
        np.random.normal(0.001, 0.01, 100),  # Regime calmo
        np.random.normal(-0.002, 0.04, 100)  # Regime volátil
    ])
    
    # Calcular temperatura
    temp_calc = TemperaturaInformacao()
    
    print("Temperatura por método:")
    for metodo in ['volatilidade', 'entropia', 'hibrido']:
        temp = temp_calc.serie_temperatura(retornos, metodo)
        print(f"  {metodo}: média={np.mean(temp):.4f}, max={np.max(temp):.4f}")
    
    # Temperatura dinâmica
    volumes = 1e9 * np.abs(np.random.lognormal(0, 0.5, n))
    precos = 50000 * np.exp(np.cumsum(retornos))
    
    temp_din = TemperaturaInformacaoDinamica()
    temp_serie = temp_din.serie_temperatura_dinamica(retornos, volumes, precos)
    
    print(f"\nTemperatura dinâmica:")
    print(f"  Regime calmo (média): {np.mean(temp_serie[:100]):.4f}")
    print(f"  Regime volátil (média): {np.mean(temp_serie[100:]):.4f}")
    
    # Classificar regimes
    classif = RegimeTemperatura()
    regimes = classif.serie_regimes(temp_serie)
    
    print(f"\nDistribuição de regimes:")
    for regime in ['frio', 'morno', 'quente']:
        count = sum(1 for r in regimes if r == regime)
        print(f"  {regime}: {count} ({100*count/n:.1f}%)")
