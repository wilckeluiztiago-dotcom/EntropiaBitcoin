# -*- coding: utf-8 -*-
"""
Módulo: simulacao_monte_carlo.py
Descrição: Simulação Monte Carlo para geração de cenários de preço do Bitcoin.
           Utiliza o propagador MaxEnt para gerar trajetórias consistentes com a teoria.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import warnings

from .config import PARAMETROS, CONSTANTES
from .propagador_estocastico import PropagadorMaxEnt, PropagadorWiener
from .densidade_estados import DensidadeEstadosMercado


@dataclass
class ResultadoSimulacao:
    """Estrutura para armazenar resultados de simulação."""
    trajetorias: np.ndarray
    preco_medio: np.ndarray
    percentil_5: np.ndarray
    percentil_25: np.ndarray
    percentil_50: np.ndarray
    percentil_75: np.ndarray
    percentil_95: np.ndarray
    estatisticas: Dict[str, float]


class SimuladorMonteCarlo:
    """
    Simulador Monte Carlo para geração de cenários de preço.
    
    Utiliza o propagador estocástico MaxEnt para gerar trajetórias
    que são consistentes com a teoria de máxima entropia no espaço de ação.
    """
    
    def __init__(
        self,
        numero_simulacoes: int = None,
        horizonte: int = None,
        semente: int = None
    ):
        """
        Inicializa o simulador Monte Carlo.
        
        Args:
            numero_simulacoes: Número de trajetórias a gerar
            horizonte: Dias de previsão
            semente: Semente para reprodutibilidade
        """
        self.numero_simulacoes = numero_simulacoes or PARAMETROS.numero_simulacoes
        self.horizonte = horizonte or PARAMETROS.horizonte_previsao
        self.semente = semente or PARAMETROS.semente_aleatoria
        
        # Configurar estado aleatório
        np.random.seed(self.semente)
        
        # Propagador padrão
        self.propagador = PropagadorMaxEnt(permitir_saltos=True)
        
    def simular_trajetorias_gbm(
        self,
        preco_inicial: float,
        volatilidade: float,
        deriva: float = 0.0
    ) -> np.ndarray:
        """
        Simula trajetórias usando Movimento Browniano Geométrico.
        
        dS/S = μdt + σdW
        
        Args:
            preco_inicial: Preço inicial
            volatilidade: Volatilidade anualizada
            deriva: Drift anualizado
            
        Returns:
            Array (n_simulacoes, horizonte + 1) de trajetórias
        """
        n = self.numero_simulacoes
        T = self.horizonte
        
        # Parâmetros diários
        dt = 1.0 / 252  # Fração do ano
        mu_diario = deriva * dt
        sigma_diario = volatilidade * np.sqrt(dt)
        
        # Gerar incrementos
        np.random.seed(self.semente)
        dW = np.random.normal(0, 1, (n, T))
        
        # Retornos log-normais
        retornos = (mu_diario - 0.5 * sigma_diario ** 2) + sigma_diario * dW
        
        # Construir trajetórias
        log_precos = np.zeros((n, T + 1))
        log_precos[:, 0] = np.log(preco_inicial)
        log_precos[:, 1:] = np.log(preco_inicial) + np.cumsum(retornos, axis=1)
        
        return np.exp(log_precos)
    
    def simular_trajetorias_maxent(
        self,
        preco_inicial: float,
        volatilidade: float,
        eta: float,
        intensidade_salto: float = 0.02,
        tamanho_salto: float = 0.05
    ) -> np.ndarray:
        """
        Simula trajetórias usando o propagador MaxEnt com saltos.
        
        Combina:
        1. Componente difusivo (Wiener)
        2. Componente de salto (Poisson composto)
        3. Modulação pela temperatura de informação
        
        Args:
            preco_inicial: Preço inicial
            volatilidade: Volatilidade base
            eta: Multiplicador de Lagrange
            intensidade_salto: λ para processo de salto
            tamanho_salto: Tamanho médio dos saltos
            
        Returns:
            Array de trajetórias
        """
        n = self.numero_simulacoes
        T = self.horizonte
        
        # Configurar propagador
        self.propagador.eta = eta
        self.propagador.intensidade_salto = intensidade_salto
        self.propagador.tamanho_medio_salto = tamanho_salto
        
        # Gerar trajetórias
        trajetorias = np.zeros((n, T + 1))
        trajetorias[:, 0] = preco_inicial
        
        np.random.seed(self.semente)
        
        for sim in range(n):
            for t in range(T):
                trajetorias[sim, t + 1:] = self.propagador.gerar_trajetoria(
                    trajetorias[sim, t],
                    T - t,
                    volatilidade=volatilidade
                )[1:]
                break  # Apenas uma trajetória por simulação
        
        return trajetorias
    
    def simular_trajetorias_hibrido(
        self,
        preco_inicial: float,
        volatilidade_historica: float,
        retornos_historicos: np.ndarray,
        eta: float = None
    ) -> np.ndarray:
        """
        Simulação híbrida que combina GBM com características
        empíricas dos retornos históricos.
        
        Inclui:
        - Fat tails (t-Student)
        - Clustering de volatilidade
        - Correlação volume-volatilidade
        
        Args:
            preco_inicial: Preço inicial
            volatilidade_historica: Volatilidade observada
            retornos_historicos: Retornos para bootstrap
            eta: Multiplicador de Lagrange
            
        Returns:
            Array de trajetórias
        """
        n = self.numero_simulacoes
        T = self.horizonte
        
        # Estimar parâmetros das distribuições empíricas
        media_ret = np.mean(retornos_historicos)
        std_ret = np.std(retornos_historicos)
        
        # Estimar graus de liberdade para t-Student (caudas pesadas)
        curtose = np.mean(((retornos_historicos - media_ret) / std_ret) ** 4)
        nu = max(4, 6 / (curtose - 3 + CONSTANTES.epsilon))  # Aproximação
        
        # Configurar temperatura de informação
        if eta is None:
            eta = PARAMETROS.eta_inicial
        
        # Fator de escala baseado em eta
        # Maior eta → menor temperatura → menor incerteza → menor volatilidade
        fator_escala = 1.0 / np.sqrt(eta)
        
        trajetorias = np.zeros((n, T + 1))
        trajetorias[:, 0] = preco_inicial
        
        np.random.seed(self.semente)
        
        for sim in range(n):
            # Volatilidade inicial
            vol_atual = volatilidade_historica
            
            for t in range(T):
                # Atualização GARCH-like da volatilidade
                if t > 0:
                    retorno_anterior = np.log(trajetorias[sim, t] / trajetorias[sim, t - 1])
                    vol_atual = np.sqrt(
                        0.1 * retorno_anterior ** 2 +
                        0.85 * vol_atual ** 2 +
                        0.05 * volatilidade_historica ** 2
                    )
                
                # Gerar retorno: t-Student com volatilidade dinâmica
                innovacao = np.random.standard_t(nu)
                retorno = media_ret + vol_atual * fator_escala * innovacao / np.sqrt(nu / (nu - 2))
                
                # Adicionar possível salto
                if np.random.random() < 0.02:  # 2% de chance de salto
                    salto = np.random.normal(0, 0.05)
                    retorno += salto
                
                trajetorias[sim, t + 1] = trajetorias[sim, t] * np.exp(retorno)
        
        return trajetorias
    
    def calcular_estatisticas(
        self,
        trajetorias: np.ndarray
    ) -> ResultadoSimulacao:
        """
        Calcula estatísticas das trajetórias simuladas.
        
        Args:
            trajetorias: Array (n_sim, horizonte + 1)
            
        Returns:
            ResultadoSimulacao com estatísticas
        """
        # Percentis
        percentil_5 = np.percentile(trajetorias, 5, axis=0)
        percentil_25 = np.percentile(trajetorias, 25, axis=0)
        percentil_50 = np.percentile(trajetorias, 50, axis=0)
        percentil_75 = np.percentile(trajetorias, 75, axis=0)
        percentil_95 = np.percentile(trajetorias, 95, axis=0)
        
        preco_medio = np.mean(trajetorias, axis=0)
        
        # Estatísticas finais
        precos_finais = trajetorias[:, -1]
        preco_inicial = trajetorias[0, 0]
        
        retornos_totais = np.log(precos_finais / preco_inicial)
        
        estatisticas = {
            'preco_inicial': preco_inicial,
            'preco_final_medio': np.mean(precos_finais),
            'preco_final_mediano': np.median(precos_finais),
            'preco_final_std': np.std(precos_finais),
            'retorno_medio': np.mean(retornos_totais),
            'retorno_std': np.std(retornos_totais),
            'prob_alta': np.mean(precos_finais > preco_inicial),
            'prob_queda_10pct': np.mean(precos_finais < 0.9 * preco_inicial),
            'prob_alta_10pct': np.mean(precos_finais > 1.1 * preco_inicial),
            'VaR_95': np.percentile(precos_finais, 5),
            'CVaR_95': np.mean(precos_finais[precos_finais <= np.percentile(precos_finais, 5)]),
            'max_drawdown_medio': self._calcular_max_drawdown_medio(trajetorias)
        }
        
        return ResultadoSimulacao(
            trajetorias=trajetorias,
            preco_medio=preco_medio,
            percentil_5=percentil_5,
            percentil_25=percentil_25,
            percentil_50=percentil_50,
            percentil_75=percentil_75,
            percentil_95=percentil_95,
            estatisticas=estatisticas
        )
    
    def _calcular_max_drawdown_medio(
        self,
        trajetorias: np.ndarray
    ) -> float:
        """Calcula maximum drawdown médio das trajetórias."""
        n = trajetorias.shape[0]
        drawdowns = np.zeros(n)
        
        for i in range(n):
            pico = np.maximum.accumulate(trajetorias[i])
            dd = (trajetorias[i] - pico) / pico
            drawdowns[i] = np.min(dd)
        
        return np.mean(drawdowns)
    
    def simular_completo(
        self,
        preco_inicial: float,
        volatilidade: float,
        retornos_historicos: np.ndarray = None,
        eta: float = None,
        metodo: str = 'hibrido'
    ) -> ResultadoSimulacao:
        """
        Executa simulação completa e retorna resultados.
        
        Args:
            preco_inicial: Preço inicial
            volatilidade: Volatilidade
            retornos_historicos: Retornos para calibração
            eta: Multiplicador de Lagrange
            metodo: 'gbm', 'maxent', ou 'hibrido'
            
        Returns:
            ResultadoSimulacao
        """
        if metodo == 'gbm':
            trajetorias = self.simular_trajetorias_gbm(
                preco_inicial,
                volatilidade
            )
        elif metodo == 'maxent':
            trajetorias = self.simular_trajetorias_maxent(
                preco_inicial,
                volatilidade,
                eta or PARAMETROS.eta_inicial
            )
        else:
            if retornos_historicos is None:
                retornos_historicos = np.random.normal(0.001, 0.02, 252)
            
            trajetorias = self.simular_trajetorias_hibrido(
                preco_inicial,
                volatilidade,
                retornos_historicos,
                eta
            )
        
        return self.calcular_estatisticas(trajetorias)


class AnaliseCenarios:
    """
    Análise de cenários específicos baseada nas simulações.
    """
    
    def __init__(self, resultado: ResultadoSimulacao):
        """
        Inicializa análise.
        
        Args:
            resultado: Resultado da simulação Monte Carlo
        """
        self.resultado = resultado
        self.trajetorias = resultado.trajetorias
        
    def probabilidade_atingir_preco(
        self,
        preco_alvo: float,
        tipo: str = 'superior'
    ) -> float:
        """
        Calcula probabilidade de atingir um preço alvo.
        
        Args:
            preco_alvo: Preço a ser atingido
            tipo: 'superior' ou 'inferior'
            
        Returns:
            Probabilidade
        """
        if tipo == 'superior':
            # Probabilidade de alcançar ou exceder preço_alvo
            atingiu = np.any(self.trajetorias >= preco_alvo, axis=1)
        else:
            # Probabilidade de cair até preço_alvo
            atingiu = np.any(self.trajetorias <= preco_alvo, axis=1)
        
        return np.mean(atingiu)
    
    def tempo_primeira_passagem(
        self,
        preco_alvo: float,
        tipo: str = 'superior'
    ) -> Dict[str, float]:
        """
        Calcula estatísticas do tempo de primeira passagem.
        
        Args:
            preco_alvo: Preço alvo
            tipo: 'superior' ou 'inferior'
            
        Returns:
            Dicionário com estatísticas
        """
        tempos = []
        
        for traj in self.trajetorias:
            if tipo == 'superior':
                indices = np.where(traj >= preco_alvo)[0]
            else:
                indices = np.where(traj <= preco_alvo)[0]
            
            if len(indices) > 0:
                tempos.append(indices[0])
        
        if len(tempos) == 0:
            return {
                'media': np.nan,
                'mediana': np.nan,
                'prob_atingir': 0.0
            }
        
        return {
            'media': np.mean(tempos),
            'mediana': np.median(tempos),
            'std': np.std(tempos),
            'prob_atingir': len(tempos) / len(self.trajetorias)
        }
    
    def cenarios_extremos(
        self,
        n_piores: int = 10,
        n_melhores: int = 10
    ) -> Dict[str, np.ndarray]:
        """
        Identifica cenários extremos.
        
        Args:
            n_piores: Número de piores cenários
            n_melhores: Número de melhores cenários
            
        Returns:
            Dicionário com trajetórias extremas
        """
        precos_finais = self.trajetorias[:, -1]
        
        indices_ordenados = np.argsort(precos_finais)
        
        return {
            'piores': self.trajetorias[indices_ordenados[:n_piores]],
            'melhores': self.trajetorias[indices_ordenados[-n_melhores:]]
        }


if __name__ == "__main__":
    print("=== Teste do Módulo de Simulação Monte Carlo ===\n")
    
    # Parâmetros
    preco_inicial = 50000.0
    volatilidade = 0.60  # Volatilidade anualizada do Bitcoin
    
    # Criar simulador
    simulador = SimuladorMonteCarlo(
        numero_simulacoes=500,
        horizonte=30,
        semente=42
    )
    
    # Gerar retornos históricos simulados
    np.random.seed(42)
    retornos_hist = np.random.normal(0.001, 0.02, 252)
    
    print("Simulando trajetórias...")
    resultado = simulador.simular_completo(
        preco_inicial=preco_inicial,
        volatilidade=volatilidade,
        retornos_historicos=retornos_hist,
        metodo='hibrido'
    )
    
    print("\n=== Estatísticas da Simulação ===")
    for nome, valor in resultado.estatisticas.items():
        if isinstance(valor, float):
            print(f"  {nome}: {valor:.2f}")
        else:
            print(f"  {nome}: {valor}")
    
    # Análise de cenários
    analise = AnaliseCenarios(resultado)
    
    print("\n=== Análise de Cenários ===")
    print(f"Prob. preço > 60000: {analise.probabilidade_atingir_preco(60000, 'superior'):.2%}")
    print(f"Prob. preço < 40000: {analise.probabilidade_atingir_preco(40000, 'inferior'):.2%}")
    
    tempo_60k = analise.tempo_primeira_passagem(60000, 'superior')
    print(f"\nTempo para atingir 60000:")
    print(f"  Média: {tempo_60k['media']:.1f} dias")
    print(f"  Probabilidade: {tempo_60k['prob_atingir']:.2%}")
