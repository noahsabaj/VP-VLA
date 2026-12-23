class SAM3VLBackboneTri:
    def __init__(self, scalp, visual, text):
        pass

    def forward_image(self, samples, need_interactive_out=True, need_propagation_out=True):
        assert not need_interactive_out and not need_propagation_out
        return samples

    def forward_text(self, captions, input_boxes=None, additional_text=None, device="cuda"):
        return list(captions)
