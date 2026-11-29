class _Accelerator:
    def device_name(self, *args):
        return "cpu"


def get_accelerator():
    return _Accelerator()
