def cbrt_newton(x, a):
  return x - (x*x*x+3*x*x+2*x-6*a) / (3*x*x+6*x+2) 

def cbrt_halley(x, a):
  return x - x *  ( x * x * x - a) / (2 * x * x * x - a)


for i in range(2, 1000):
  x = i**(1/3)
  for j in range(20):
    x = cbrt_newton(x, i)
    #print(x, x*x*x+3*x*x+2*x-6*i)
  print(i, x)
