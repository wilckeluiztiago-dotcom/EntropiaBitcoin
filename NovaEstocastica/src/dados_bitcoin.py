# -*- coding: utf-8 -*-
"""
Módulo: dados_bitcoin.py
Descrição: Coleta e processamento de dados históricos do Bitcoin.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from datetime import datetime, timedelta
import warnings

try:
    import yfinance as yf
except ImportError:
    yf = None
    warnings.warn("yfinance não instalado. Usando dados sintéticos.")

from .config import PARAMETROS


class ColetorDadosBitcoin:
    """
    Classe para coleta e processamento de dados do Bitcoin.
    Implementa coleta via API e processamento para o modelo MaxEnt.
    """
    
    def __init__(
        self,
        simbolo: str = None,
        data_inicio: str = None,
        data_fim: str = None
    ):
        """
        Inicializa o coletor de dados.
        
        Args:
            simbolo: Símbolo do ativo (ex: 'BTC-USD')
            data_inicio: Data inicial no formato 'YYYY-MM-DD'
            data_fim: Data final no formato 'YYYY-MM-DD'
        """
        self.simbolo = simbolo or PARAMETROS.simbolo_bitcoin
        self.data_inicio = data_inicio or PARAMETROS.data_inicio
        self.data_fim = data_fim or PARAMETROS.data_fim
        
        self.dados_brutos: Optional[pd.DataFrame] = None
        self.dados_processados: Optional[pd.DataFrame] = None
        
    def coletar_dados_yahoo(self) -> pd.DataFrame:
        """
        Coleta dados do Bitcoin via Yahoo Finance.
        
        Returns:
            DataFrame com dados OHLCV do Bitcoin
        """
        if yf is None:
            print("AVISO: yfinance não disponível. Gerando dados sintéticos.")
            return self._gerar_dados_sinteticos()
        
        try:
            print(f"Coletando dados de {self.simbolo}...")
            print(f"Período: {self.data_inicio} a {self.data_fim}")
            
            ticker = yf.Ticker(self.simbolo)
            dados = ticker.history(
                start=self.data_inicio,
                end=self.data_fim,
                interval="1d"
            )
            
            if dados.empty:
                print("AVISO: Nenhum dado retornado. Gerando dados sintéticos.")
                return self._gerar_dados_sinteticos()
            
            # Renomear colunas para português
            dados = dados.rename(columns={
                'Open': 'abertura',
                'High': 'maxima',
                'Low': 'minima',
                'Close': 'fechamento',
                'Volume': 'volume'
            })
            
            self.dados_brutos = dados[['abertura', 'maxima', 'minima', 'fechamento', 'volume']]
            print(f"Coletados {len(self.dados_brutos)} registros.")
            
            return self.dados_brutos
            
        except Exception as e:
            print(f"Erro ao coletar dados: {e}")
            print("Gerando dados sintéticos...")
            return self._gerar_dados_sinteticos()
    
    def _gerar_dados_sinteticos(self) -> pd.DataFrame:
        """
        Gera dados sintéticos do Bitcoin para testes.
        Usa movimento Browniano geométrico com saltos.
        
        Returns:
            DataFrame com dados sintéticos
        """
        np.random.seed(PARAMETROS.semente_aleatoria)
        
        # Parâmetros do GBM com saltos
        preco_inicial = 30000.0
        mu = 0.0005  # Deriva diária
        sigma = 0.03  # Volatilidade diária
        lambda_salto = 0.02  # Probabilidade de salto
        tamanho_salto_medio = 0.05  # Tamanho médio do salto
        
        # Gerar datas
        data_inicio = pd.to_datetime(self.data_inicio)
        data_fim = pd.to_datetime(self.data_fim)
        datas = pd.date_range(start=data_inicio, end=data_fim, freq='D')
        n_dias = len(datas)
        
        # Gerar retornos com componente de salto
        retornos_continuos = np.random.normal(mu, sigma, n_dias)
        
        # Adicionar saltos (processo de Poisson composto)
        saltos = np.random.binomial(1, lambda_salto, n_dias)
        tamanho_saltos = np.random.normal(0, tamanho_salto_medio, n_dias) * saltos
        
        retornos_totais = retornos_continuos + tamanho_saltos
        
        # Calcular preços de fechamento
        log_precos = np.log(preco_inicial) + np.cumsum(retornos_totais)
        precos_fechamento = np.exp(log_precos)
        
        # Gerar OHLCV sintético
        ruido_intraday = 0.01
        precos_abertura = precos_fechamento * (1 + np.random.normal(0, ruido_intraday, n_dias))
        precos_maxima = np.maximum(precos_abertura, precos_fechamento) * (1 + np.abs(np.random.normal(0, ruido_intraday, n_dias)))
        precos_minima = np.minimum(precos_abertura, precos_fechamento) * (1 - np.abs(np.random.normal(0, ruido_intraday, n_dias)))
        
        # Volume sintético (correlacionado com volatilidade)
        volume_base = 1e9
        volatilidade_local = np.abs(retornos_totais) / sigma
        volume = volume_base * (1 + 2 * volatilidade_local) * np.abs(np.random.lognormal(0, 0.5, n_dias))
        
        dados = pd.DataFrame({
            'abertura': precos_abertura,
            'maxima': precos_maxima,
            'minima': precos_minima,
            'fechamento': precos_fechamento,
            'volume': volume
        }, index=datas)
        
        self.dados_brutos = dados
        print(f"Gerados {len(dados)} registros sintéticos.")
        
        return dados
    
    def processar_dados(self, dados: pd.DataFrame = None) -> pd.DataFrame:
        """
        Processa os dados brutos adicionando métricas derivadas.
        
        Args:
            dados: DataFrame com dados OHLCV (opcional)
            
        Returns:
            DataFrame processado com métricas adicionais
        """
        if dados is None:
            dados = self.dados_brutos
        
        if dados is None:
            raise ValueError("Nenhum dado disponível para processar.")
        
        df = dados.copy()
        
        # --- Retornos ---
        df['retorno_simples'] = df['fechamento'].pct_change()
        df['retorno_log'] = np.log(df['fechamento'] / df['fechamento'].shift(1))
        
        # --- Volatilidade ---
        janela = PARAMETROS.janela_volatilidade
        df['volatilidade_realizada'] = df['retorno_log'].rolling(window=janela).std() * np.sqrt(252)
        
        # Range-based volatility (Parkinson)
        df['volatilidade_parkinson'] = np.sqrt(
            (np.log(df['maxima'] / df['minima']) ** 2) / (4 * np.log(2))
        )
        
        # --- Amplitude ---
        df['amplitude_diaria'] = (df['maxima'] - df['minima']) / df['fechamento']
        
        # --- Volume normalizado ---
        df['volume_normalizado'] = df['volume'] / df['volume'].rolling(window=janela).mean()
        
        # --- Momentum e Tendência ---
        df['momentum_5d'] = df['fechamento'] / df['fechamento'].shift(5) - 1
        df['momentum_21d'] = df['fechamento'] / df['fechamento'].shift(21) - 1
        df['sma_21'] = df['fechamento'].rolling(window=21).mean()
        df['sma_50'] = df['fechamento'].rolling(window=50).mean()
        df['desvio_sma21'] = (df['fechamento'] - df['sma_21']) / df['sma_21']
        
        # --- Métricas para o Modelo MaxEnt ---
        # Energia cinética (proxy para ação)
        df['energia_cinetica'] = 0.5 * (df['retorno_log'] ** 2)
        
        # Ação local (integrada ao longo do tempo)
        df['acao_local'] = df['energia_cinetica'].rolling(window=janela).sum()
        
        # Remover NaNs iniciais
        df = df.dropna()
        
        self.dados_processados = df
        print(f"Dados processados: {len(df)} registros válidos.")
        
        return df
    
    def obter_retornos(self, tipo: str = 'log') -> np.ndarray:
        """
        Retorna série de retornos.
        
        Args:
            tipo: 'log' para retornos logarítmicos, 'simples' para retornos simples
            
        Returns:
            Array NumPy com retornos
        """
        if self.dados_processados is None:
            raise ValueError("Dados não processados. Execute processar_dados() primeiro.")
        
        coluna = 'retorno_log' if tipo == 'log' else 'retorno_simples'
        return self.dados_processados[coluna].values
    
    def obter_precos(self) -> np.ndarray:
        """Retorna série de preços de fechamento."""
        if self.dados_processados is None:
            raise ValueError("Dados não processados. Execute processar_dados() primeiro.")
        return self.dados_processados['fechamento'].values
    
    def obter_volatilidade(self) -> np.ndarray:
        """Retorna série de volatilidade realizada."""
        if self.dados_processados is None:
            raise ValueError("Dados não processados. Execute processar_dados() primeiro.")
        return self.dados_processados['volatilidade_realizada'].values
    
    def obter_estatisticas_descritivas(self) -> Dict[str, float]:
        """
        Calcula estatísticas descritivas dos dados.
        
        Returns:
            Dicionário com estatísticas
        """
        if self.dados_processados is None:
            raise ValueError("Dados não processados.")
        
        retornos = self.obter_retornos('log')
        
        estatisticas = {
            'media_retorno_diario': np.mean(retornos),
            'desvio_padrao_retorno': np.std(retornos),
            'assimetria': self._calcular_assimetria(retornos),
            'curtose': self._calcular_curtose(retornos),
            'retorno_anualizado': np.mean(retornos) * 252,
            'volatilidade_anualizada': np.std(retornos) * np.sqrt(252),
            'sharpe_ratio': (np.mean(retornos) * 252) / (np.std(retornos) * np.sqrt(252)),
            'max_drawdown': self._calcular_max_drawdown(),
            'preco_minimo': np.min(self.obter_precos()),
            'preco_maximo': np.max(self.obter_precos()),
            'preco_atual': self.obter_precos()[-1],
            'numero_observacoes': len(retornos)
        }
        
        return estatisticas
    
    def _calcular_assimetria(self, dados: np.ndarray) -> float:
        """Calcula assimetria (skewness)."""
        n = len(dados)
        media = np.mean(dados)
        std = np.std(dados)
        return (n / ((n - 1) * (n - 2))) * np.sum(((dados - media) / std) ** 3)
    
    def _calcular_curtose(self, dados: np.ndarray) -> float:
        """Calcula curtose (kurtosis) em excesso."""
        n = len(dados)
        media = np.mean(dados)
        std = np.std(dados)
        kurt = np.mean(((dados - media) / std) ** 4)
        return kurt - 3  # Curtose em excesso
    
    def _calcular_max_drawdown(self) -> float:
        """Calcula maximum drawdown."""
        precos = self.obter_precos()
        pico = np.maximum.accumulate(precos)
        drawdown = (precos - pico) / pico
        return np.min(drawdown)
    
    def dividir_treino_teste(
        self,
        proporcao_treino: float = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Divide dados em conjuntos de treino e teste.
        
        Args:
            proporcao_treino: Proporção para treino (0-1)
            
        Returns:
            Tupla (dados_treino, dados_teste)
        """
        if proporcao_treino is None:
            proporcao_treino = PARAMETROS.proporcao_treino
        
        if self.dados_processados is None:
            raise ValueError("Dados não processados.")
        
        n = len(self.dados_processados)
        indice_corte = int(n * proporcao_treino)
        
        dados_treino = self.dados_processados.iloc[:indice_corte]
        dados_teste = self.dados_processados.iloc[indice_corte:]
        
        print(f"Treino: {len(dados_treino)} registros")
        print(f"Teste: {len(dados_teste)} registros")
        
        return dados_treino, dados_teste


def carregar_dados_bitcoin() -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Função auxiliar para carregar e processar dados do Bitcoin.
    
    Returns:
        Tupla (DataFrame processado, estatísticas)
    """
    coletor = ColetorDadosBitcoin()
    coletor.coletar_dados_yahoo()
    dados = coletor.processar_dados()
    estatisticas = coletor.obter_estatisticas_descritivas()
    
    return dados, estatisticas


if __name__ == "__main__":
    print("=== Teste do Módulo de Coleta de Dados ===\n")
    
    coletor = ColetorDadosBitcoin()
    dados_brutos = coletor.coletar_dados_yahoo()
    dados_processados = coletor.processar_dados()
    
    print("\n=== Estatísticas Descritivas ===")
    estatisticas = coletor.obter_estatisticas_descritivas()
    for nome, valor in estatisticas.items():
        print(f"  {nome}: {valor:.6f}")
    
    print("\n=== Amostra dos Dados Processados ===")
    print(dados_processados.tail())
