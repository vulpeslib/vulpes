import math

def get_ij(n):
  s = (math.sqrt(1+8*n)-1)/2
  s = int(math.trunc(s)) # can be done with 1 assembly instruction https://www.felixcloutier.com/x86/cvttsd2si
  ss = s*(s+1)//2
  ss1 = (s+1)*(s+2)//2
  if ss1 <= n:
    ss = ss1
    s += 1
  assert s*(s+1)//2 <= n
  assert n < (s+1)*(s+2)//2
  k = n - ss
  i = s - k
  j = k
  return i, j

for n in range(20):
  print(n, get_ij(n))