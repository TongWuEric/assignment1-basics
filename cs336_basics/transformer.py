from typing import Iterable, Iterator
import torch
import math
import numpy
from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math
import numpy.typing as npt
class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        """
        Construct a linear transformation module. This function should accept the following parameters:
        in_features: int final dimension of the input
        out_features: int final dimension of the output
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        #All weight needs to initialize with truncated normal distribution!
        self.weight = torch.nn.Parameter(torch.empty((out_features, in_features)))
        std = 1
        torch.nn.init.trunc_normal_(self.weight, std=std, a = -3 * std, b = 3*std)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the linear transformation to the input."""
        #matmul broadcasting https://docs.pytorch.org/docs/2.11/generated/torch.matmul.html
        return torch.matmul(x, self.weight.T)

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        """
        Construct an embedding module. This function should accept the following parameters:
        num_embeddings: int Size of the vocabulary
        embedding_dim: int Dimension of the embedding vectors, i.e., dmodel
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = torch.nn.Parameter(torch.empty((num_embeddings, embedding_dim)))
        std = 1
        torch.nn.init.trunc_normal_(self.weight, std=std, a = -3 * std, b = 3*std)
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Lookup the embedding vectors for the given token IDs."""
        # When you pass an index tensor into a matrix container without using commas (i.e., weight[token_ids] 
        # instead of weight[rows, cols]), Python understands that the indexes apply only to the first dimension 
        # (dimension 0) of the container.
        return self.weight[token_ids]
    
class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        Construct the RMSNorm module. This function should accept the following parameters:
        d_model: int Hidden dimension of the model
        eps: float = 1e-5 Epsilon value for numerical stability
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.g = torch.nn.Parameter(torch.empty((d_model,)))
        std = 1
        torch.nn.init.trunc_normal_(self.g, std=std, a = -3 * std, b = 3*std)
    def forward(self, x: torch.Tensor) -> torch.Tensor :
        """Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape."""
        in_dtype = x.dtype
        x = x.to(torch.float32)
        result = x * self.g / torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return result.to(in_dtype)

class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        """Given the weights of a SwiGLU network, return
        the output of your implementation with these weights.

        Args:
            d_model (int): Dimensionality of the feedforward input and output.
            d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
            w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
            w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
            w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
            in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.
        """
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = torch.nn.Parameter(torch.empty((d_ff, d_model)))#128x64
        self.w2 = torch.nn.Parameter(torch.empty((d_model, d_ff)))#64x128
        self.w3 = torch.nn.Parameter(torch.empty((d_ff, d_model)))#128x64
        torch.nn.init.trunc_normal_(self.w1, mean=0.0, std=1.0, a=-3.0, b=3.0)
        torch.nn.init.trunc_normal_(self.w2, mean=0.0, std=1.0, a=-3.0, b=3.0)
        torch.nn.init.trunc_normal_(self.w3, mean=0.0, std=1.0, a=-3.0, b=3.0)
    def SiLU(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)
    def forward(self, x: torch.Tensor) -> torch.Tensor :
        ##boardcasting https://docs.pytorch.org/docs/2.11/notes/broadcasting.html#broadcasting-semantics
        ##matmul broadcasting https://docs.pytorch.org/docs/2.11/generated/torch.matmul.html
        #support both matmul and elementwise. 
        #if the matrix is NdxNd (N>2), the last two dimensions are used for the matrix multiplication, and the other dimensions are treated as batch dimensions.
        temp = self.SiLU(x.matmul(self.w1.T))#4x12x64@64x128 -> 4x12x128
        temp = temp * x.matmul(self.w3.T) #4x12x128 * 4x12x64@64x128 -> 4x12x128 (elementwise)
        temp = temp.matmul(self.w2.T) #4x12x128@128x64 -> 4x12x64
        return temp
    
class RoPE(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """Construct the RoPE module and create buffers if needed.
        theta: float Θ value for the RoPE
        d_k: int dimension of query and key vectors
        max_seq_len: int Maximum sequence length that will be inputted
        device: torch.device | None = None Device to store the buffer on
        ROPE:https://zhuanlan.zhihu.com/p/647109286
        """
        #register_buffer: register_buffer is a method used to register a tensor that is part of a module's state but is not a learnable parameter
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        sinusoids = self.precompute_frequency_cache()
        self.register_buffer("cos_cache", sinusoids.cos(), persistent=False)
        self.register_buffer("sin_cache", sinusoids.sin(), persistent=False)
        
    def precompute_frequency_cache(self) -> torch.Tensor:
        result = torch.zeros((self.max_seq_len, self.d_k //2))
        for i in range(self.max_seq_len):
            #compute one R_i for each position and store it in the cache.
            for k in range(0, self.d_k, 2):
                frequency_i_k = i/(self.theta ** ((k / self.d_k)))
                result[i, k//2] = torch.tensor(frequency_i_k)
        return result
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape
        Note that you should tolerate x with an arbitrary number of batch dimensions. You should
        assume that the token positions are a tensor of shape (..., seq_len) specifying the token
        positions of x along the sequence dimension.
        """
        #Batching Behavior: For tensors with shapes \((\dots, i, j)\) and \((\dots, j, k)\), 
        # the last two dimensions are multiplied, resulting in a shape \((\dots, i, k)\).
        # Broadcasting: The batch dimensions (all dimensions except the last two) must be broadcastable. 
        # For example, a shape of \((10, 1, 5, 2)\) can broadcast with \((10, 3, 2, 4)\).
        # 这里的 x 是输入的稠密向量，token_positions 是 token 的位置信息
        cos = self.cos_cache[token_positions] #self.max_seq_len, self.d_k //2
        sin = self.sin_cache[token_positions] #self.max_seq_len, self.d_k //2
        cos = cos.unsqueeze(0) #self.max_seq_len, self.d_k //2 -> 1, self.max_seq_len, self.d_k //2
        sin = sin.unsqueeze(0) #self.max_seq_len, self.d_k //2 -> 1, self.max_seq_len, self.d_k //2
        x1 = x[...,0::2] # 偶数位置 x: (..., seq_len, d_k//2)
        x2 = x[...,1::2] # 奇数位置 x: (..., seq_len, d_k//2)
        output1 = x1 * cos - x2 * sin # 偶数位置乘以 cos，奇数位置乘以 sin  (..., seq_len, d_k//2)
        output2 = x1 * sin + x2 * cos # 偶数位置乘以 sin，奇数位置乘以 cos (..., seq_len, d_k//2)
        #https://stackoverflow.com/questions/54307225/stack-vs-cat-in-pytorch
        #However, the order of elements may differ.stack interleaves them, while cat concatenates them along the specified dimension.
        out = torch.stack([output1, output2], dim=-1)# [batch, seq_len, d_k//2, 2]
        out = out.flatten(-2)# [batch, seq_len, d_k]
        return out
    
def Softmax(in_features: torch.Tensor, dim: int) -> torch.Tensor:
    """Compute the softmax of the input tensor along the specified dimension."""
    #https://pytorch.org/docs/2.11/generated/torch.nn.Softmax.html
    max_value = in_features.max(dim=dim).values #(2,)
    res = in_features - max_value.unsqueeze(dim) #2x2-2x1=2x2
    res = torch.exp(res)/torch.exp(res).sum(dim=dim, keepdim=True)#2x2/2x1=2x2
    return res

def SoftmaxTemperature(in_features: torch.Tensor, dim: int, temperature: float) -> torch.Tensor:
    """Compute the softmax of the input tensor along the specified dimension."""
    #https://pytorch.org/docs/2.11/generated/torch.nn.Softmax.html
    max_value = in_features.max(dim=dim).values #(2,)
    res = in_features - max_value.unsqueeze(dim) #2x2-2x1=2x2
    res = torch.exp(res/temperature)/torch.exp(res/temperature).sum(dim=dim, keepdim=True)#2x2/2x1=2x2
    return res

def Nucleus():
    return

def Attention(Q: torch.tensor, K: torch.tensor, V: torch.tensor, mask: torch.tensor):
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    d_k = Q.shape[-1]
    res = Q.matmul(K.transpose(-2,-1))/math.sqrt(d_k) #queries x keys
    if mask is not None:
        res = res.masked_fill(~mask, float('-inf'))
    res = Softmax(res,-1).matmul(V)
    return res
    
class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, q_proj_weight: torch.tensor, k_proj_weight: torch.tensor, v_proj_weight: torch.tensor, o_proj_weight: torch.tensor):
        """
        Given the key, query, and value projection weights of a naive unbatched
        implementation of multi-head attention, return the output of an optimized batched
        implementation. This implementation should handle the key, query, and value projections
        for all heads in a single matrix multiply.
        This function should not use RoPE.
        See section 3.2.2 of Vaswani et al., 2017.

        Args:
            d_model (int): Dimensionality of the feedforward input and output.
            num_heads (int): Number of heads to use in multi-headed attention.
            max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
            q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
            k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
            v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
            o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
            in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

        Returns:
            Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
            implementation with the given QKV projection weights and input features.
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dk = self.dv = (self.d_model // self.num_heads)
        self.q_proj_weight = q_proj_weight
        self.k_proj_weight = k_proj_weight
        self.v_proj_weight = v_proj_weight
        self.o_proj_weight = o_proj_weight

    def forward(self, in_features: torch.tensor) -> torch.Tensor :
        Q = in_features.matmul(self.q_proj_weight.transpose(-2,-1)) #... sequence_length hdk
        K = in_features.matmul(self.k_proj_weight.transpose(-2,-1)) #... sequence_length hdk
        V = in_features.matmul(self.v_proj_weight.transpose(-2,-1)) #... sequence_length hdv
        res = []
        for i in range(self.num_heads):
            Q_i = Q[...,i*self.dk: (i+1)*self.dk]#... sequence_length dk
            K_i = K[...,i*self.dk: (i+1)*self.dk]#... sequence_length dk
            V_i = V[...,i*self.dv: (i+1)*self.dv]#... sequence_length dv
            mask = torch.tril(torch.ones(Q_i.shape[-2], K_i.shape[-2], dtype=torch.bool))
            temp = Attention(Q_i, K_i, V_i, mask) #... sequence_length d_v
            res.append(temp) 
        res = torch.cat(res, dim=-1)#... sequence_length h*d_v
        return res.matmul(self.o_proj_weight.transpose(-2,-1))

class MultiHeadAttentionRope(torch.nn.Module):
    def __init__(self, d_model: int,
                 num_heads: int, 
                 max_seq_len: int, 
                 theta: float,
                 device=None):
        """
        Given the key, query, and value projection weights of a naive unbatched
        implementation of multi-head attention, return the output of an optimized batched
        implementation. This implementation should handle the key, query, and value projections
        for all heads in a single matrix multiply.
        This version of MHA should include RoPE.
        In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
        See section 3.2.2 of Vaswani et al., 2017.

        Args:
            d_model (int): Dimensionality of the feedforward input and output.
            num_heads (int): Number of heads to use in multi-headed attention.
            max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
            theta (float): RoPE parameter.
            q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
            k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
            v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
            o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
            in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
            token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

        Returns:
            Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
            implementation with the given QKV projection weights and input features.
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dk = self.dv = (self.d_model // self.num_heads)#16
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.q_proj_weight = torch.nn.Parameter(torch.empty((d_model, d_model)))
        self.k_proj_weight = torch.nn.Parameter(torch.empty((d_model, d_model)))
        self.v_proj_weight = torch.nn.Parameter(torch.empty((d_model, d_model)))
        self.o_proj_weight = torch.nn.Parameter(torch.empty((d_model, d_model)))            
        self.rope = RoPE(theta,self.dk,max_seq_len)
        std = 1
        torch.nn.init.trunc_normal_(self.q_proj_weight, std=std, a = -3 * std, b = 3*std)
        torch.nn.init.trunc_normal_(self.k_proj_weight, std=std, a = -3 * std, b = 3*std)
        torch.nn.init.trunc_normal_(self.v_proj_weight, std=std, a = -3 * std, b = 3*std)
        torch.nn.init.trunc_normal_(self.o_proj_weight, std=std, a = -3 * std, b = 3*std)    
    
    def forward(self, in_features: torch.tensor,token_positions: torch.tensor) -> torch.Tensor :
        Q = in_features.matmul(self.q_proj_weight.transpose(-2,-1)) #... sequence_length hdk
        K = in_features.matmul(self.k_proj_weight.transpose(-2,-1)) #... sequence_length hdk
        V = in_features.matmul(self.v_proj_weight.transpose(-2,-1)) #... sequence_length hdv
        res = []
        for i in range(self.num_heads):
            Q_i = Q[...,i*self.dk: (i+1)*self.dk]#... sequence_length dk
            K_i = K[...,i*self.dk: (i+1)*self.dk]#... sequence_length dk
            V_i = V[...,i*self.dv: (i+1)*self.dv]#... sequence_length dv
            Q_i = self.rope(Q_i,token_positions).squeeze(0)
            K_i = self.rope(K_i,token_positions).squeeze(0)
            mask = torch.tril(torch.ones(Q_i.shape[-2], K_i.shape[-2], dtype=torch.bool,device=self.device))
            temp = Attention(Q_i, K_i, V_i, mask) #... sequence_length d_v
            res.append(temp) 
        res = torch.cat(res, dim=-1)#... sequence_length h*d_v
        return res.matmul(self.o_proj_weight.transpose(-2,-1))

class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model: int,num_heads: int, d_ff: int, max_seq_len: int, theta: float, weights: dict = None, device=None):
        """
        Given the weights of a pre-norm Transformer block and input features,
        return the output of running the Transformer block on the input features.

        This function should use RoPE.
        Depending on your implementation, you may simply need to pass the relevant args
        to your TransformerBlock constructor, or you may need to initialize your own RoPE
        class and pass that instead.

        Args:
            d_model (int): The dimensionality of the Transformer block input.
            num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
                evenly divisible by `num_heads`.
            d_ff (int): Dimensionality of the feed-forward inner layer.
            max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
            theta (float): RoPE parameter.
            weights (dict[str, Tensor]):
                State dict of our reference implementation.
                The keys of this dictionary are:
                - `attn.q_proj.weight`
                    The query projections for all `num_heads` attention heads.
                    Shape is (d_model, d_model).
                    The rows are ordered by matrices of shape (num_heads, d_k),
                    so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
                - `attn.k_proj.weight`
                    The key projections for all `num_heads` attention heads.
                    Shape is (d_model, d_model).
                    The rows are ordered by matrices of shape (num_heads, d_k),
                    so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
                - `attn.v_proj.weight`
                    The value projections for all `num_heads` attention heads.
                    Shape is (d_model, d_model).
                    The rows are ordered by matrices of shape (num_heads, d_v),
                    so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
                - `attn.output_proj.weight`
                    Weight of the multi-head self-attention output projection
                    Shape is (d_model, d_model).
                - `ln1.weight`
                    Weights of affine transform for the first RMSNorm
                    applied in the transformer block.
                    Shape is (d_model,).
                - `ffn.w1.weight`
                    Weight of the first linear transformation in the FFN.
                    Shape is (d_model, d_ff).
                - `ffn.w2.weight`
                    Weight of the second linear transformation in the FFN.
                    Shape is (d_ff, d_model).
                - `ffn.w3.weight`
                    Weight of the third linear transformation in the FFN.
                    Shape is (d_model, d_ff).
                - `ln2.weight`
                    Weights of affine transform for the second RMSNorm
                    applied in the transformer block.
                    Shape is (d_model,).
            in_features (Float[Tensor, "batch sequence_length d_model"]):
                Tensor to run your implementation on.

        Returns:
            Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
            running the Transformer block on the input features while using RoPE.
        """
        super().__init__()
        self.weights = weights
        self.max_seq_len = max_seq_len

        self.MultiHeadAttentionRope = MultiHeadAttentionRope(d_model, 
                                                             num_heads,
                                                             max_seq_len,
                                                             theta)

        self.RMSNorm1 = RMSNorm(d_model)
        self.RMSNorm2 = RMSNorm(d_model)       
        self.swiglu  = SwiGLU(d_model, d_ff)
        if self.weights is not None:
            self.MultiHeadAttentionRope.load_state_dict({
            "q_proj_weight": self.weights["attn.q_proj.weight"],
            "k_proj_weight": self.weights["attn.k_proj.weight"],
            "v_proj_weight": self.weights["attn.v_proj.weight"],
            "o_proj_weight": self.weights["attn.output_proj.weight"]
            })
            self.RMSNorm1.load_state_dict({"g": self.weights["ln1.weight"]})
            self.RMSNorm2.load_state_dict({"g": self.weights["ln2.weight"]})
            self.swiglu.load_state_dict({
            "w1": self.weights["ffn.w1.weight"],
            "w2": self.weights["ffn.w2.weight"],
            "w3": self.weights["ffn.w3.weight"],
            })
    def forward(self, in_features: torch.tensor) -> torch.Tensor :
        token_positions = range(in_features.shape[-2])
        res = self.RMSNorm1(in_features)
        res = self.MultiHeadAttentionRope(res,token_positions) + in_features
        temp = res        
        res = self.RMSNorm2(res)
        res = self.swiglu(res) + temp

        return res
  
class TransformerLM(torch.nn.Module):
    def __init__(self, vocab_size: int,
                        context_length: int,
                        d_model: int,
                        num_layers: int,
                        num_heads: int,
                        d_ff: int,
                        rope_theta: float,
                        weights: dict  = None):
        """Given the weights of a Transformer language model and input indices,
        return the output of running a forward pass on the input indices.

        This function should use RoPE.

        Args:
            vocab_size (int): The number of unique items in the output vocabulary to be predicted.
            context_length (int): The maximum number of tokens to process at once.
            d_model (int): The dimensionality of the model embeddings and sublayer outputs.
            num_layers (int): The number of Transformer layers to use.
            num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
                evenly divisible by `num_heads`.
            d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
            rope_theta (float): The RoPE $\Theta$ parameter.
            weights (dict[str, Tensor]):
                State dict of our reference implementation. {num_layers} refers to an
                integer between `0` and `num_layers - 1` (the layer index).
                The keys of this dictionary are:
                - `token_embeddings.weight`
                    Token embedding matrix. Shape is (vocab_size, d_model).
                - `layers.{num_layers}.attn.q_proj.weight`
                    The query projections for all `num_heads` attention heads.
                    Shape is (num_heads * (d_model / num_heads), d_model).
                    The rows are ordered by matrices of shape (num_heads, d_k),
                    so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
                - `layers.{num_layers}.attn.k_proj.weight`
                    The key projections for all `num_heads` attention heads.
                    Shape is (num_heads * (d_model / num_heads), d_model).
                    The rows are ordered by matrices of shape (num_heads, d_k),
                    so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
                - `layers.{num_layers}.attn.v_proj.weight`
                    The value projections for all `num_heads` attention heads.
                    Shape is (num_heads * (d_model / num_heads), d_model).
                    The rows are ordered by matrices of shape (num_heads, d_v),
                    so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
                - `layers.{num_layers}.attn.output_proj.weight`
                    Weight of the multi-head self-attention output projection
                    Shape is ((d_model / num_heads) * num_heads, d_model).
                - `layers.{num_layers}.ln1.weight`
                    Weights of affine transform for the first RMSNorm
                    applied in the transformer block.
                    Shape is (d_model,).
                - `layers.{num_layers}.ffn.w1.weight`
                    Weight of the first linear transformation in the FFN.
                    Shape is (d_model, d_ff).
                - `layers.{num_layers}.ffn.w2.weight`
                    Weight of the second linear transformation in the FFN.
                    Shape is (d_ff, d_model).
                - `layers.{num_layers}.ffn.w3.weight`
                    Weight of the third linear transformation in the FFN.
                    Shape is (d_model, d_ff).
                - `layers.{num_layers}.ln2.weight`
                    Weights of affine transform for the second RMSNorm
                    applied in the transformer block.
                    Shape is (d_model,).
                - `ln_final.weight`
                    Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                    Shape is (d_model, ).
                - `lm_head.weight`
                    Weights of the language model output embedding.
                    Shape is (vocab_size, d_model).
            in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
                `sequence_length` is at most `context_length`.

        Returns:
            Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
            next-word distribution for each token. !!!! the output is the next-word distribution for each token!!!
        """
        super().__init__()
        #init the modules first then use load_state_dict to load the weights!
        self.embedding = Embedding(vocab_size,d_model)
        self.RMSNorm = RMSNorm(d_model)
        self.linear = Linear(d_model, vocab_size) 
        # You need to use nn.ModuleList when you want to store a collection of neural network layers in a list format, 
        # while ensuring that PyTorch automatically registers their parameters so they can be optimized during training.
        # If you use a standard Python list (e.g., self.layers = [nn.Linear(10, 10), ...] instead), 
        # PyTorch will remain unaware of those layers. Consequently, their weights will not update during gradient descent, 
        # and they will be omitted when you save the model using model.state_dict()      
        if weights is not None:
            self.transformerBlocks = []
            for i in range(num_layers):
                weights_i = {"attn.q_proj.weight": weights["layers."+str(i)+".attn.q_proj.weight"],
                            "attn.k_proj.weight": weights["layers."+str(i)+".attn.k_proj.weight"],
                            "attn.v_proj.weight": weights["layers."+str(i)+".attn.v_proj.weight"],
                            "attn.output_proj.weight": weights["layers."+str(i)+".attn.output_proj.weight"],
                            "ln1.weight": weights["layers."+str(i)+".ln1.weight"],
                            "ffn.w1.weight": weights["layers."+str(i)+".ffn.w1.weight"],
                            "ffn.w2.weight": weights["layers."+str(i)+".ffn.w2.weight"],
                            "ffn.w3.weight": weights["layers."+str(i)+".ffn.w3.weight"],
                            "ln2.weight": weights["layers."+str(i)+".ln2.weight"]}
                self.transformerBlocks.append(TransformerBlock(d_model, 
                                                            num_heads,
                                                            d_ff,
                                                            context_length,
                                                            rope_theta,
                                                            weights_i))
            self.transformerBlocks = torch.nn.ModuleList(self.transformerBlocks)
        else:
            self.transformerBlocks = torch.nn.ModuleList(
                [
                    TransformerBlock(d_model, 
                                    num_heads,
                                    d_ff,
                                    context_length,
                                    rope_theta)
                    for _ in range(num_layers)
                ]
            )

        if weights is not None:
            self.embedding.load_state_dict({"weight": weights["token_embeddings.weight"]})
            self.RMSNorm.load_state_dict({"g": weights["ln_final.weight"]})
            self.linear.load_state_dict({"weight": weights["lm_head.weight"]})
            

    def forward(self, in_indices: torch.tensor) -> torch.Tensor :
        res = self.embedding(in_indices)
        # print("embedding res, ", res)
        for transformerBlocks in self.transformerBlocks:
            res = transformerBlocks(res)
            # print("transformerBlocks res, ", res)
        res = self.RMSNorm(res)
        # print("RMSNorm res, ", res)
        res = self.linear(res)
        # print("linear res, ", res)
        # res = Softmax(res,dim=-1)
        return res

def CrossEntropy(inputs: torch.tensor, targets: torch.tensor):
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            !!!unnormalized logit!!! of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the !!!index of the correct class!!.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    # LogSoftmax
    res = inputs - inputs.max(dim=-1,keepdim=True).values
    xi = res[torch.arange(res.shape[0]),targets]
    lse = torch.log(torch.exp(res).sum(dim=-1,keepdim=True))
    res = (lse - xi).mean()
    return res

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), weight_decay=0.01, eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr,
                    "betas": betas,
                    "weight_decay": weight_decay,
                    "eps": eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate
            betas = group["betas"] # Get the learning rate
            weight_decay = group["weight_decay"] # Get the learning rate
            eps = group["eps"] # Get the learning rate
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 1) # Get iteration number from the state, or initial value.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                                # 初始化状态
                if len(state) == 0:
                    state['m'] = torch.zeros_like(p.data) #动量
                    state['v'] = torch.zeros_like(p.data) #RMS
                
                state['m'] = betas[0]*state['m']+(1-betas[0])*grad
                state['v'] = betas[1]*state['v']+(1-betas[1])*(grad**2)

                lr_adjusted = lr*(math.sqrt(1-betas[1]**t)/(1-betas[0]**t))
                p.data -= (lr_adjusted*state['m']) / (torch.sqrt(state['v']) + eps) # Update weight tensor in-place.
                p.data -= (lr*weight_decay*p.data)    
                state["t"] = t + 1 # Increment iteration number.            

def LearningRateSchedule(it: int,
                         max_learning_rate: float,
                         min_learning_rate: float,
                         warmup_iters: int,
                         cosine_cycle_iters: int):
        """
        Given the parameters of a cosine learning rate decay schedule (with linear
        warmup) and an iteration number, return the learning rate at the given
        iteration under the specified schedule.

        Args:
            it (int): Iteration number to get learning rate for.
            max_learning_rate (float): alpha_max, the maximum learning rate for
                cosine learning rate schedule (with warmup).
            min_learning_rate (float): alpha_min, the minimum / final learning rate for
                the cosine learning rate schedule (with warmup).
            warmup_iters (int): T_w, the number of iterations to linearly warm-up
                the learning rate.
            cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

        Returns:
            Learning rate at the given iteration under the specified schedule.
        """
        if it < warmup_iters:
            return max_learning_rate * it / warmup_iters
        elif it > cosine_cycle_iters:
            return min_learning_rate
        else:
            return min_learning_rate + (max_learning_rate - min_learning_rate) * (1 + math.cos(math.pi * (it - warmup_iters) / (cosine_cycle_iters - warmup_iters))) / 2

def GradientClip(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
    eps: float = 1e-6,
) -> None:
    # Calculate L2-Norm
    total_norm = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm**0.5

    # Update gradient value accroding to the factor
    clip_coef = max_l2_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)    

def DataLoading(dataset: npt.NDArray, batch_size: int, context_length: int, device: str):
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    """
    随机获取一个batch的数据,y 正好是 x 向左移动一个位置的结果。模型在看到 x 的第 i 个位置的输入时，需要努力预测出 y 在第 i 个位置的词元，这正是我们想要的“预测下一个词”的效果。
    """
    device = torch.device('cuda' if device == 'cuda' else 'cpu')
    idxs = numpy.random.randint(0,len(dataset)-context_length,size=(batch_size,))
    x = numpy.stack([dataset[i:i+context_length] for i in idxs])
    y = numpy.stack([dataset[i+1:i+context_length+1] for i in idxs])
    return (torch.tensor(x).to(device),torch.tensor(y).to(device))

def save_checkpoint(model: torch.nn.Module,optimizer: torch.optim.Optimizer,iteration: int,out: str):
    '''
    should dump all the state from the
    first three parameters into the file-like object out. You can use the state_dict method of both
    the model and the optimizer to get their relevant states and use torch.save(obj, out) to dump
    obj into out (PyTorch supports either a path or a file-like object here). A typical choice is to
    have obj be a dictionary, but you can use whatever format you want as long as you can load your
    checkpoint later.
    This function expects the following parameters:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    iteration: int
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    '''
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration
    }, out)
def load_checkpoint(src: str,model: torch.nn.Module,optimizer: torch.optim.Optimizer):
    '''
    should load a checkpoint from src (path or file-
    like object), and then recover the model and optimizer states from that checkpoint. Your
    function should return the iteration number that was saved to the checkpoint. You can use
    torch.load(src) to recover what you saved in your save_checkpoint implementation, and the
    load_state_dict method in both the model and optimizers to return them to their previous
    states.
    This function expects the following parameters:
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    '''
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    iteration = checkpoint['iteration']
    return iteration