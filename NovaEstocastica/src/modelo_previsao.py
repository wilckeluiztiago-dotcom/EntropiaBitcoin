# -*- coding: utf-8 -*-
"""
Módulo: modelo_previsao.py
Descrição: Modelo de previsão principal que integra todos os componentes MaxEnt.
           Implementa previsão do preço do Bitcoin.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
import warnings

from .config import PARAMETROS, CONSTANTES
from .dados_bitcoin import ColetorDadosBitcoin
from .entropia_shannon import CalculadorEntropia, EntropiaTemporal
from .densidade_estados import DensidadeEstados, DensidadeEstadosMercado
from .propagador_estocastico import PropagadorMaxEnt, criar_propagador
from .temperatura_informacao import TemperaturaInformacaoDinamica, RegimeTemperatura
from .acao_mercado import AcaoMercadoAdaptativa, AcaoLivre
from .simulacao_monte_carlo import SimuladorMonteCarlo, ResultadoSimulacao


@dataclass
class ResultadoPrevisao:
    """Estrutura para armazenar resultados de previsão."""
    
    # Previsões pontuais
    preco_esperado: float
    preco_mediano: float
    
    # Intervalos de confiança
    intervalo_50: Tuple[float, float]
    intervalo_80: Tuple[float, float]
    intervalo_95: Tuple[float, float]
    
    # Série de previsão
    serie_previsao: np.ndarray
    percentis: Dict[str, np.ndarray]
    
    # Métricas do modelo
    temperatura_atual: float
    eta_atual: float
    entropia_atual: float
    regime_mercado: str
    
    # Probabilidades
    probabilidade_alta: float
    probabilidade_queda: float
    
    # Simulação completa
    simulacao: Optional[ResultadoSimulacao] = None


class ModeloPrevisaoMaxEnt:
    """
    Modelo de previsão de Bitcoin baseado na teoria MaxEnt.
    
    Integra:
    1. Propagador estocástico MaxEnt
    2. Densidade de estados adaptativa
    3. Temperatura de informação dinâmica
    4. Simulação Monte Carlo
    
    A previsão é feita evoluindo a distribuição de probabilidade
    de preços usando o propagador MaxEnt calibrado nos dados históricos.
    """
    
    def __init__(
        self,
        horizonte: int = None,
        numero_simulacoes: int = None
    ):
        """
        Inicializa o modelo de previsão.
        
        Args:
            horizonte: Horizonte de previsão em dias
            numero_simulacoes: Número de simulações Monte Carlo
        """
        self.horizonte = horizonte or PARAMETROS.horizonte_previsao
        self.numero_simulacoes = numero_simulacoes or PARAMETROS.numero_simulacoes
        
        # Componentes do modelo
        self.coletor_dados = ColetorDadosBitcoin()
        self.calculador_entropia = CalculadorEntropia()
        self.entropia_temporal = EntropiaTemporal()
        self.temperatura = TemperaturaInformacaoDinamica()
        self.classificador_regime = RegimeTemperatura()
        self.acao_mercado = AcaoMercadoAdaptativa()
        self.simulador = SimuladorMonteCarlo(
            numero_simulacoes=self.numero_simulacoes,
            horizonte=self.horizonte
        )
        
        # Dados e parâmetros calibrados
        self.dados_processados = None
        self.parametros_calibrados = {}
        self.is_fitted = False
        
    def carregar_dados(self) -> None:
        """Carrega e processa dados do Bitcoin."""
        print("Carregando dados do Bitcoin...")
        self.coletor_dados.coletar_dados_yahoo()
        self.dados_processados = self.coletor_dados.processar_dados()
        print(f"  {len(self.dados_processados)} observações carregadas.")
    
    def calibrar(self, dados=None) -> Dict[str, float]:
        """
        Calibra os parâmetros do modelo com dados históricos.
        
        Args:
            dados: DataFrame com dados (opcional, usa dados carregados)
            
        Returns:
            Dicionário com parâmetros calibrados
        """
        if dados is not None:
            self.dados_processados = dados
        elif self.dados_processados is None:
            self.carregar_dados()
        
        df = self.dados_processados
        
        print("Calibrando modelo...")
        
        # Extrair séries
        retornos = df['retorno_log'].values
        precos = df['fechamento'].values
        volumes = df['volume'].values
        
        # 1. Calibrar volatilidade
        volatilidade = np.std(retornos) * np.sqrt(252)
        
        # 2. Calcular entropia média
        entropia_media = np.mean(self.entropia_temporal.entropia_movel(retornos))
        
        # 3. Calcular temperatura de informação
        temperaturas = self.temperatura.serie_temperatura_dinamica(
            retornos, volumes, precos
        )
        temperatura_media = np.mean(temperaturas[~np.isnan(temperaturas)])
        
        # 4. Calcular eta (multiplicador de Lagrange)
        eta = 1.0 / (temperatura_media + CONSTANTES.epsilon)
        
        # 5. Calibrar parâmetros de salto
        # Identificar saltos como retornos > 3 desvios padrão
        limiar_salto = 3 * np.std(retornos)
        saltos = np.abs(retornos) > limiar_salto
        intensidade_salto = np.mean(saltos)  # Frequência de saltos
        tamanho_salto = np.mean(np.abs(retornos[saltos])) if np.any(saltos) else 0.05
        
        # 6. Parâmetros de ação
        acoes = self.acao_mercado.calcular_acao_com_memoria(precos, volumes)
        acao_media = np.mean(acoes[~np.isnan(acoes)])
        
        # Armazenar parâmetros calibrados
        self.parametros_calibrados = {
            'volatilidade': volatilidade,
            'volatilidade_diaria': np.std(retornos),
            'deriva': np.mean(retornos) * 252,
            'entropia_media': entropia_media,
            'temperatura_media': temperatura_media,
            'eta': eta,
            'intensidade_salto': intensidade_salto,
            'tamanho_salto': tamanho_salto,
            'acao_media': acao_media,
            'preco_atual': precos[-1],
            'retornos_historicos': retornos
        }
        
        self.is_fitted = True
        
        print("Parâmetros calibrados:")
        for nome, valor in self.parametros_calibrados.items():
            if isinstance(valor, float):
                print(f"  {nome}: {valor:.6f}")
        
        return self.parametros_calibrados
    
    def prever(
        self,
        horizonte: int = None,
        metodo_simulacao: str = 'hibrido'
    ) -> ResultadoPrevisao:
        """
        Executa previsão do preço do Bitcoin.
        
        Args:
            horizonte: Horizonte de previsão (dias)
            metodo_simulacao: 'gbm', 'maxent', ou 'hibrido'
            
        Returns:
            ResultadoPrevisao com previsões e intervalos
        """
        if not self.is_fitted:
            self.calibrar()
        
        horizonte = horizonte or self.horizonte
        
        print(f"\nExecutando previsão para {horizonte} dias...")
        
        # Obter parâmetros
        preco_atual = self.parametros_calibrados['preco_atual']
        volatilidade = self.parametros_calibrados['volatilidade']
        eta = self.parametros_calibrados['eta']
        retornos_hist = self.parametros_calibrados['retornos_historicos']
        
        # Atualizar simulador
        self.simulador.horizonte = horizonte
        
        # Executar simulação Monte Carlo
        resultado_mc = self.simulador.simular_completo(
            preco_inicial=preco_atual,
            volatilidade=volatilidade,
            retornos_historicos=retornos_hist,
            eta=eta,
            metodo=metodo_simulacao
        )
        
        # Extrair previsões
        precos_finais = resultado_mc.trajetorias[:, -1]
        
        # Calcular métricas atuais
        retornos_recentes = retornos_hist[-21:]
        precos_recentes = self.dados_processados['fechamento'].values[-21:]
        volumes_recentes = self.dados_processados['volume'].values[-21:]
        
        temperatura_atual = self.temperatura.calcular_temperatura_multivariate(
            retornos_recentes,
            volumes_recentes,
            precos_recentes
        )
        
        entropia_atual = self.calculador_entropia.entropia_shannon(retornos_recentes)
        
        temperaturas_hist = self.temperatura.serie_temperatura_dinamica(
            retornos_hist,
            self.dados_processados['volume'].values,
            self.dados_processados['fechamento'].values
        )
        regime = self.classificador_regime.classificar_regime(
            temperatura_atual,
            temperaturas_hist
        )
        
        # Construir resultado
        resultado = ResultadoPrevisao(
            preco_esperado=resultado_mc.estatisticas['preco_final_medio'],
            preco_mediano=resultado_mc.estatisticas['preco_final_mediano'],
            intervalo_50=(
                np.percentile(precos_finais, 25),
                np.percentile(precos_finais, 75)
            ),
            intervalo_80=(
                np.percentile(precos_finais, 10),
                np.percentile(precos_finais, 90)
            ),
            intervalo_95=(
                np.percentile(precos_finais, 2.5),
                np.percentile(precos_finais, 97.5)
            ),
            serie_previsao=resultado_mc.preco_medio,
            percentis={
                'p5': resultado_mc.percentil_5,
                'p25': resultado_mc.percentil_25,
                'p50': resultado_mc.percentil_50,
                'p75': resultado_mc.percentil_75,
                'p95': resultado_mc.percentil_95
            },
            temperatura_atual=temperatura_atual,
            eta_atual=1.0 / (temperatura_atual + CONSTANTES.epsilon),
            entropia_atual=entropia_atual,
            regime_mercado=regime,
            probabilidade_alta=resultado_mc.estatisticas['prob_alta'],
            probabilidade_queda=1 - resultado_mc.estatisticas['prob_alta'],
            simulacao=resultado_mc
        )
        
        self._imprimir_resultado(resultado)
        
        return resultado
    
    def _imprimir_resultado(self, resultado: ResultadoPrevisao) -> None:
        """Imprime resumo do resultado."""
        print("\n" + "=" * 60)
        print("RESULTADO DA PREVISÃO - MODELO MAXENT")
        print("=" * 60)
        
        print(f"\nRegime de Mercado: {resultado.regime_mercado.upper()}")
        print(f"Temperatura de Informação: {resultado.temperatura_atual:.4f}")
        print(f"η (Lagrange): {resultado.eta_atual:.4f}")
        print(f"Entropia: {resultado.entropia_atual:.4f}")
        
        print("\n--- Previsões de Preço ---")
        print(f"Preço Esperado: ${resultado.preco_esperado:,.2f}")
        print(f"Preço Mediano:  ${resultado.preco_mediano:,.2f}")
        
        print(f"\nIntervalo 50%: [${resultado.intervalo_50[0]:,.2f} - ${resultado.intervalo_50[1]:,.2f}]")
        print(f"Intervalo 80%: [${resultado.intervalo_80[0]:,.2f} - ${resultado.intervalo_80[1]:,.2f}]")
        print(f"Intervalo 95%: [${resultado.intervalo_95[0]:,.2f} - ${resultado.intervalo_95[1]:,.2f}]")
        
        print("\n--- Probabilidades ---")
        print(f"Prob. de Alta:  {resultado.probabilidade_alta:.1%}")
        print(f"Prob. de Queda: {resultado.probabilidade_queda:.1%}")
        
        if resultado.simulacao:
            stats = resultado.simulacao.estatisticas
            print(f"\nVaR 95%:  ${stats['VaR_95']:,.2f}")
            print(f"CVaR 95%: ${stats['CVaR_95']:,.2f}")
        
        print("=" * 60)
    
    def obter_metricas_modelo(self) -> Dict[str, float]:
        """
        Retorna métricas calculadas do modelo.
        
        Returns:
            Dicionário com métricas
        """
        if not self.is_fitted:
            return {}
        
        df = self.dados_processados
        retornos = df['retorno_log'].values
        precos = df['fechamento'].values
        volumes = df['volume'].values
        
        # Calcular séries
        entropias = self.entropia_temporal.entropia_movel(retornos)
        temperaturas = self.temperatura.serie_temperatura_dinamica(
            retornos, volumes, precos
        )
        acoes = self.acao_mercado.calcular_acao_com_memoria(precos, volumes)
        
        return {
            'entropia_media': np.nanmean(entropias),
            'entropia_std': np.nanstd(entropias),
            'temperatura_media': np.nanmean(temperaturas),
            'temperatura_std': np.nanstd(temperaturas),
            'acao_media': np.nanmean(acoes),
            'acao_std': np.nanstd(acoes),
            'correlacao_entropia_vol': np.corrcoef(
                entropias[~np.isnan(entropias)],
                np.abs(retornos[~np.isnan(entropias)])
            )[0, 1] if np.sum(~np.isnan(entropias)) > 10 else 0
        }


def executar_previsao_bitcoin() -> Tuple[ResultadoPrevisao, Dict]:
    """
    Função principal para executar previsão do Bitcoin.
    
    Returns:
        Tupla (ResultadoPrevisao, métricas)
    """
    modelo = ModeloPrevisaoMaxEnt(
        horizonte=PARAMETROS.horizonte_previsao,
        numero_simulacoes=PARAMETROS.numero_simulacoes
    )
    
    modelo.carregar_dados()
    modelo.calibrar()
    
    resultado = modelo.prever(metodo_simulacao='hibrido')
    metricas = modelo.obter_metricas_modelo()
    
    return resultado, metricas


if __name__ == "__main__":
    print("=== Modelo de Previsão MaxEnt para Bitcoin ===\n")
    
    resultado, metricas = executar_previsao_bitcoin()
    
    print("\n=== Métricas do Modelo ===")
    for nome, valor in metricas.items():
        print(f"  {nome}: {valor:.4f}")
