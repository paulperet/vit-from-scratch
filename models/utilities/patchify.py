import torch

# From the paper: (H, W, C) -> (N, P^2*C)
def image_to_patches(inputs, res_patch):
    C = inputs.shape[-3]
    H = inputs.shape[-2]
    W = inputs.shape[-1]

    N = int((H*W) / (res_patch**2))

    return inputs.reshape((N, int(C*res_patch**2)))

# From the paper: (H, W, C) -> (N, P^2*C)
def image_to_patches_sequential(inputs, res_patch):

    C = inputs.shape[-3]
    H = inputs.shape[-2]
    W = inputs.shape[-1]

    N = int((H*W) / (res_patch**2))

    res = torch.empty((N, int(C*res_patch**2)))

    for i in range(int(H / res_patch)):
        for j in range(int(W / res_patch)):
            res[(i*int(W / res_patch)) + j] = inputs[:, :, i*16:i*16+16, j*16:j*16+16].flatten()

    return res

if __name__ == "__main__":

    inputs = torch.randn(1, 3, 256, 256)

    patches = image_to_patches_sequential(inputs, 16)

    print("Sequential: ")
    print(patches.shape)
    print(f"Patch 1: {torch.equal(inputs[:, :, :16, :16].flatten(), patches[0])}")
    print(f"Patch 2: {torch.equal(inputs[:, :, :16, 16:32].flatten(), patches[1])}")

    patches = image_to_patches(inputs, 16)
    
    print("Reshaping: ")
    print(patches.shape)
    print(f"Patch 1: {torch.equal(inputs[:, :, :16, :16].flatten(), patches[0])}")
    print(f"Patch 2: {torch.equal(inputs[:, :, :16, 16:32].flatten(), patches[1])}")