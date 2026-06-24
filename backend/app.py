"""
app.py — Backend Flask para o agente NEAT Flappy Bird

Endpoints:
  GET  /           → status da API
  POST /predict    → recebe estado do jogo, retorna ação do agente
  GET  /info       → informações sobre o modelo carregado

Uso:
  pip install flask joblib neat-python
  python app.py
"""

import os
import sys
import pickle
import joblib
import neat

from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Caminho base ───────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, '..', 'modelo', 'modelo.pkl')
CONFIG_PATH = os.path.join(BASE_DIR, 'neat_config.txt')

# ── Função de transformação de features ────────────
SCREEN_W  = 400
SCREEN_H  = 600
PIPE_GAP  = 160
BIRD_X    = 80

def get_vision(state):
    """
    Converte estado bruto do jogo nas 4 entradas normalizadas da rede neural.
    Deve ser idêntica à função homônima em train_neat.py.
    """
    bird_y, bird_vy, pipe_dist, gap_y = state
    v0 = max(-1.0, min(1.0, bird_vy / 15.0))
    max_dist = float(SCREEN_W - BIRD_X)
    v1 = 1.0 - max(0.0, min(1.0, pipe_dist / max_dist))
    bottom_opening = gap_y + PIPE_GAP / 2.0
    v2 = max(0.0, min(1.0, max(0.0, bottom_opening - bird_y) / SCREEN_H))
    top_opening = gap_y - PIPE_GAP / 2.0
    v3 = max(0.0, min(1.0, max(0.0, bird_y - top_opening) / SCREEN_H))
    return [v0, v1, v2, v3]


# ── Carregamento do modelo (uma única vez ao iniciar) ──────────────────────────
print(f'Carregando modelo de {MODEL_PATH} ...')

def _load_model(model_path, config_path_fallback):
    """
    Suporta dois formatos de bundle:
      1. bundle com 'genome' e 'config' já como objetos neat (gerado por gerar_modelo_pkl.py)
      2. bundle com '_genome_pickle_bytes' — carrega genome via pickle e config do disco
    """
    bundle = joblib.load(model_path)

    if 'genome' in bundle and 'config' in bundle:
        genome = bundle['genome']
        config = bundle['config']
    elif '_genome_pickle_bytes' in bundle:
        import pickle
        genome = pickle.loads(bundle['_genome_pickle_bytes'])
        config = neat.Config(
            neat.DefaultGenome, neat.DefaultReproduction,
            neat.DefaultSpeciesSet, neat.DefaultStagnation,
            config_path_fallback
        )
    else:
        raise ValueError('Formato de modelo.pkl não reconhecido.')

    return genome, config, bundle

try:
    genome, config, bundle = _load_model(MODEL_PATH, CONFIG_PATH)
    FLAP_THRESHOLD = bundle.get('flap_threshold', 0.6)
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    MODEL_INFO = {
        'fitness':        round(float(bundle.get('fitness') or genome.fitness or 0), 2),
        'n_nodes':        bundle.get('n_nodes') or len(genome.nodes),
        'n_connections':  bundle.get('n_connections') or len(genome.connections),
        'flap_threshold': FLAP_THRESHOLD,
        'feature_names':  bundle.get('feature_names',
                                     ['v0_vel_norm', 'v1_prox_cano',
                                      'v2_acima_vao', 'v3_abaixo_vao']),
    }
    print('Modelo carregado com sucesso ✓')
    print(f"  Fitness: {MODEL_INFO['fitness']}  |  "
          f"Nós: {MODEL_INFO['n_nodes']}  |  "
          f"Conexões: {MODEL_INFO['n_connections']}")
except Exception as e:
    print(f'ERRO ao carregar modelo: {e}')
    net = None
    MODEL_INFO = {}
    FLAP_THRESHOLD = 0.52


# ── App Flask ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)   # permite requisições do frontend


@app.route('/')
def index():
    """Status da API."""
    return jsonify({
        'status':  'online',
        'modelo':  'NEAT Flappy Bird',
        'pronto':  net is not None,
        'endpoint': 'POST /predict  →  { bird_y, bird_vy, pipe_dist, gap_y }',
    })


@app.route('/info')
def info():
    """Retorna metadados do modelo carregado."""
    if not MODEL_INFO:
        return jsonify({'erro': 'Modelo não carregado'}), 503
    return jsonify(MODEL_INFO)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Recebe o estado do jogo e retorna a decisão do agente NEAT.

    Body JSON esperado:
        {
          "bird_y":    300.0,   # posição vertical do pássaro (px)
          "bird_vy":   0.0,     # velocidade vertical (px/frame)
          "pipe_dist": 150.0,   # distância horizontal até o cano (px)
          "gap_y":     250.0    # centro vertical do vão do cano (px)
        }

    Resposta:
        {
          "action":     1,              # 0=não pular, 1=pular
          "action_label": "PULAR",
          "output":     0.823,          # saída bruta da rede [0,1]
          "threshold":  0.6,
          "vision":     [v0, v1, v2, v3]
        }
    """
    if net is None:
        return jsonify({'erro': 'Modelo não está disponível'}), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({'erro': 'Body JSON inválido ou ausente'}), 400

    # Valida campos obrigatórios
    campos = ['bird_y', 'bird_vy', 'pipe_dist', 'gap_y']
    faltando = [c for c in campos if c not in data]
    if faltando:
        return jsonify({
            'erro': f'Campos obrigatórios ausentes: {faltando}',
            'campos_necessarios': campos,
        }), 400

    # Valida tipos numéricos
    try:
        state = (
            float(data['bird_y']),
            float(data['bird_vy']),
            float(data['pipe_dist']),
            float(data['gap_y']),
        )
    except (ValueError, TypeError) as e:
        return jsonify({'erro': f'Valores devem ser numéricos: {e}'}), 400

    # Inferência
    try:
        vision = get_vision(state)
        output = float(net.activate(vision)[0])
        action = 1 if output > FLAP_THRESHOLD else 0

        return jsonify({
            'action':       action,
            'action_label': 'PULAR' if action == 1 else 'NÃO PULAR',
            'output':       round(output, 4),
            'threshold':    FLAP_THRESHOLD,
            'vision':       [round(v, 4) for v in vision],
            'estado':       {
                'bird_y':    state[0],
                'bird_vy':   state[1],
                'pipe_dist': state[2],
                'gap_y':     state[3],
            },
        })
    except Exception as e:
        return jsonify({'erro': f'Erro na inferência: {str(e)}'}), 500


# ── Rota de teste rápido ───────────────────────────────────────────────────────
@app.route('/predict/exemplo')
def predict_exemplo():
    """Roda a predição com um estado de exemplo (útil para testar sem Postman)."""
    estado_exemplo = {
        'bird_y': 300.0,
        'bird_vy': 0.0,
        'pipe_dist': 150.0,
        'gap_y': 250.0,
    }
    if net is None:
        return jsonify({'erro': 'Modelo não carregado'}), 503

    vision = get_vision((
        estado_exemplo['bird_y'],
        estado_exemplo['bird_vy'],
        estado_exemplo['pipe_dist'],
        estado_exemplo['gap_y'],
    ))
    output = float(net.activate(vision)[0])
    action = 1 if output > FLAP_THRESHOLD else 0

    return jsonify({
        'estado_de_entrada': estado_exemplo,
        'action':       action,
        'action_label': 'PULAR' if action == 1 else 'NÃO PULAR',
        'output':       round(output, 4),
        'threshold':    FLAP_THRESHOLD,
        'vision':       [round(v, 4) for v in vision],
    })


if __name__ == '__main__':
    print('\n' + '='*50)
    print(' API NEAT Flappy Bird')
    print(' http://localhost:5000')
    print('='*50 + '\n')
    app.run(debug=True, host='0.0.0.0', port=5000)
