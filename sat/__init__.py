from .layers_con import TransformerEncoderLayer
from .models import GraphTransformerEncoder, GraphTransformer

# GraphTransformer 
#  ├── Input Embedding
#  ├── GraphTransformerEncoder
#  │     ├── TransformerEncoderLayer 1 (Structure-Aware Attention + FFN + Norm)
#  │     ├── TransformerEncoderLayer 2 (Structure-Aware Attention + FFN + Norm)
#  │     ├── ...
#  │     └── TransformerEncoderLayer N
#  ├── Readout (Pooling)
#  └── Prediction Head (MLP)
