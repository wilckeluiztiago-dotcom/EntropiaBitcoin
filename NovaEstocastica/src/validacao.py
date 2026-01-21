# -*- coding: utf-8 -*-
"""
Módulo: validacao.py
Descrição: Métricas de validação e backtesting do modelo de previsão.
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass

from .config import PARAMETROS, CONSTANTES


@dataclass
class MetricasValidacao:
    """Métricas de validação do modelo."""
    mae: float  # Mean Absolute Error
    mape: float  # Mean Absolute Percentage Error
    rmse: float  # Root Mean Square Error
    r2: float  # R-squared
    direcao_acerto: float  # Acurácia direcional
    cobertura_ic: Dict[str, float]  # Cobertura dos intervalos de confiança


class ValidadorModelo:
    """
    Validador para o modelo de previsão MaxEnt.
    Implementa backtesting e métricas de avaliação.
    """
    
    def __init__(self, janela_validacao: int = 21):
        """
        Inicializa o validador.
        
        Args:
            janela_validacao: Tamanho da janela de validação
        """
        self.janela_validacao = janela_validacao
        self.resultados_backtest = []
        
    def calcular_mae(
        self,
        valores_reais: np.ndarray,
        valores_previstos: np.ndarray
    ) -> float:
        """
        Calcula Mean Absolute Error.
        
        MAE = (1/n) Σ |y_real - y_previsto|
        
        Args:
            valores_reais: Valores observados
            valores_previstos: Valores previstos
            
        Returns:
            MAE
        """
        return np.mean(np.abs(valores_reais - valores_previstos))
    
    def calcular_mape(
        self,
        valores_reais: np.ndarray,
        valores_previstos: np.ndarray
    ) -> float:
        """
        Calcula Mean Absolute Percentage Error.
        
        MAPE = (100/n) Σ |y_real - y_previsto| / |y_real|
        
        Args:
            valores_reais: Valores observados
            valores_previstos: Valores previstos
            
        Returns:
            MAPE em percentual
        """
        # Evitar divisão por zero
        mask = np.abs(valores_reais) > CONSTANTES.epsilon
        
        erros_pct = np.abs(
            (valores_reais[mask] - valores_previstos[mask]) / valores_reais[mask]
        )
        
        return 100 * np.mean(erros_pct)
    
    def calcular_rmse(
        self,
        valores_reais: np.ndarray,
        valores_previstos: np.ndarray
    ) -> float:
        """
        Calcula Root Mean Square Error.
        
        RMSE = sqrt((1/n) Σ (y_real - y_previsto)²)
        
        Args:
            valores_reais: Valores observados
            valores_previstos: Valores previstos
            
        Returns:
            RMSE
        """
        mse = np.mean((valores_reais - valores_previstos) ** 2)
        return np.sqrt(mse)
    
    def calcular_r2(
        self,
        valores_reais: np.ndarray,
        valores_previstos: np.ndarray
    ) -> float:
        """
        Calcula coeficiente de determinação R².
        
        R² = 1 - SS_res / SS_tot
        
        Args:
            valores_reais: Valores observados
            valores_previstos: Valores previstos
            
        Returns:
            R²
        """
        ss_res = np.sum((valores_reais - valores_previstos) ** 2)
        ss_tot = np.sum((valores_reais - np.mean(valores_reais)) ** 2)
        
        if ss_tot < CONSTANTES.epsilon:
            return 0.0
        
        return 1 - (ss_res / ss_tot)
    
    def calcular_acuracia_direcional(
        self,
        retornos_reais: np.ndarray,
        retornos_previstos: np.ndarray
    ) -> float:
        """
        Calcula acurácia direcional (direção do movimento).
        
        Args:
            retornos_reais: Retornos reais
            retornos_previstos: Retornos previstos
            
        Returns:
            Proporção de acertos direcionais
        """
        direcao_real = np.sign(retornos_reais)
        direcao_prevista = np.sign(retornos_previstos)
        
        return np.mean(direcao_real == direcao_prevista)
    
    def calcular_cobertura_ic(
        self,
        valores_reais: np.ndarray,
        limites_inferiores: np.ndarray,
        limites_superiores: np.ndarray,
        nivel_confianca: float
    ) -> float:
        """
        Calcula cobertura do intervalo de confiança.
        
        Args:
            valores_reais: Valores observados
            limites_inferiores: Limites inferiores do IC
            limites_superiores: Limites superiores do IC
            nivel_confianca: Nível de confiança esperado
            
        Returns:
            Cobertura real do IC
        """
        dentro = (valores_reais >= limites_inferiores) & (valores_reais <= limites_superiores)
        return np.mean(dentro)
    
    def validar_previsao(
        self,
        valores_reais: np.ndarray,
        valores_previstos: np.ndarray,
        intervalos: Dict[str, Tuple[np.ndarray, np.ndarray]] = None
    ) -> MetricasValidacao:
        """
        Valida previsão completa e retorna métricas.
        
        Args:
            valores_reais: Valores observados
            valores_previstos: Valores previstos
            intervalos: Dicionário com intervalos de confiança
            
        Returns:
            MetricasValidacao
        """
        # Métricas básicas
        mae = self.calcular_mae(valores_reais, valores_previstos)
        mape = self.calcular_mape(valores_reais, valores_previstos)
        rmse = self.calcular_rmse(valores_reais, valores_previstos)
        r2 = self.calcular_r2(valores_reais, valores_previstos)
        
        # Acurácia direcional
        retornos_reais = np.diff(np.log(valores_reais))
        retornos_previstos = np.diff(np.log(valores_previstos))
        direcao = self.calcular_acuracia_direcional(retornos_reais, retornos_previstos)
        
        # Cobertura dos ICs
        cobertura = {}
        if intervalos:
            for nome, (inf, sup) in intervalos.items():
                nivel = float(nome.replace('ic_', '').replace('_', '.')) / 100 if '_' in nome else 0.95
                cobertura[nome] = self.calcular_cobertura_ic(valores_reais, inf, sup, nivel)
        
        return MetricasValidacao(
            mae=mae,
            mape=mape,
            rmse=rmse,
            r2=r2,
            direcao_acerto=direcao,
            cobertura_ic=cobertura
        )
    
    def backtesting_rolling(
        self,
        dados: np.ndarray,
        funcao_previsao,
        janela_treino: int = 252,
        horizonte: int = 1,
        passo: int = 1
    ) -> List[Dict]:
        """
        Executa backtesting com janela deslizante.
        
        Args:
            dados: Série de preços
            funcao_previsao: Função que recebe dados e retorna previsão
            janela_treino: Tamanho da janela de treino
            horizonte: Horizonte de previsão
            passo: Incremento da janela
            
        Returns:
            Lista de resultados do backtest
        """
        n = len(dados)
        resultados = []
        
        for t in range(janela_treino, n - horizonte, passo):
            # Dados de treino
            dados_treino = dados[:t]
            
            # Fazer previsão
            try:
                previsao = funcao_previsao(dados_treino, horizonte)
            except Exception as e:
                print(f"Erro no passo {t}: {e}")
                continue
            
            # Valor real
            valor_real = dados[t + horizonte - 1]
            
            # Armazenar resultado
            resultados.append({
                'indice': t,
                'preco_real': valor_real,
                'preco_previsto': previsao,
                'erro': valor_real - previsao,
                'erro_pct': (valor_real - previsao) / valor_real * 100
            })
        
        self.resultados_backtest = resultados
        return resultados
    
    def resumo_backtest(self) -> Dict[str, float]:
        """
        Gera resumo estatístico do backtesting.
        
        Returns:
            Dicionário com estatísticas
        """
        if not self.resultados_backtest:
            return {}
        
        erros = [r['erro'] for r in self.resultados_backtest]
        erros_pct = [r['erro_pct'] for r in self.resultados_backtest]
        reais = [r['preco_real'] for r in self.resultados_backtest]
        previstos = [r['preco_previsto'] for r in self.resultados_backtest]
        
        return {
            'n_observacoes': len(self.resultados_backtest),
            'mae': np.mean(np.abs(erros)),
            'mape': np.mean(np.abs(erros_pct)),
            'rmse': np.sqrt(np.mean(np.array(erros) ** 2)),
            'vies': np.mean(erros),
            'correlacao': np.corrcoef(reais, previstos)[0, 1]
        }


class ValidacaoCruzada:
    """
    Validação cruzada temporal para séries temporais.
    """
    
    def __init__(
        self,
        n_folds: int = None,
        proporcao_teste: float = 0.2
    ):
        """
        Inicializa validação cruzada.
        
        Args:
            n_folds: Número de folds
            proporcao_teste: Proporção para teste em cada fold
        """
        self.n_folds = n_folds or PARAMETROS.numero_folds
        self.proporcao_teste = proporcao_teste
        
    def gerar_folds(
        self,
        n_amostras: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Gera índices para validação cruzada temporal.
        
        Args:
            n_amostras: Número total de amostras
            
        Returns:
            Lista de tuplas (índices_treino, índices_teste)
        """
        folds = []
        tamanho_minimo = int(n_amostras * 0.3)  # Mínimo 30% para treino
        incremento = int((n_amostras - tamanho_minimo) / self.n_folds)
        
        for i in range(self.n_folds):
            fim_treino = tamanho_minimo + i * incremento
            inicio_teste = fim_treino
            fim_teste = min(
                fim_treino + int(n_amostras * self.proporcao_teste),
                n_amostras
            )
            
            indices_treino = np.arange(fim_treino)
            indices_teste = np.arange(inicio_teste, fim_teste)
            
            if len(indices_teste) > 0:
                folds.append((indices_treino, indices_teste))
        
        return folds


if __name__ == "__main__":
    print("=== Teste do Módulo de Validação ===\n")
    
    # Dados de teste
    np.random.seed(42)
    n = 100
    valores_reais = 50000 + np.cumsum(np.random.normal(100, 500, n))
    ruido = np.random.normal(0, 500, n)
    valores_previstos = valores_reais + ruido
    
    # Validar
    validador = ValidadorModelo()
    metricas = validador.validar_previsao(valores_reais, valores_previstos)
    
    print("Métricas de Validação:")
    print(f"  MAE:  {metricas.mae:.2f}")
    print(f"  MAPE: {metricas.mape:.2f}%")
    print(f"  RMSE: {metricas.rmse:.2f}")
    print(f"  R²:   {metricas.r2:.4f}")
    print(f"  Acurácia Direcional: {metricas.direcao_acerto:.2%}")
    
    # Validação cruzada
    cv = ValidacaoCruzada(n_folds=5)
    folds = cv.gerar_folds(n)
    
    print(f"\nValidação Cruzada ({len(folds)} folds):")
    for i, (treino, teste) in enumerate(folds):
        print(f"  Fold {i+1}: Treino={len(treino)}, Teste={len(teste)}")
