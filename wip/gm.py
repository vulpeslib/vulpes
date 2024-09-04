import quadpy
import numpy as np

scheme = quadpy.tn.grundmann_moeller(2, 9)
WX = np.hstack([scheme.weights.reshape((-1, 1)), scheme.points.T])
print(WX)

np.savetxt("/home/matteo/Documents/vulpeslib/vulpes/wip/grundammmoeller19.txt", WX)