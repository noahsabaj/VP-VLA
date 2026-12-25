class Qwen3VLTextRMSNorm:
    def forward(self, x):
        return x


class Qwen3VLTextMLP:
    def forward(self, x):
        return x


def apply_rotary_pos_emb(q, k, cos, sin):
    return q, k
