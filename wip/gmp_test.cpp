#include <gmpxx.h>
#include <iostream>

//  g++ gmp_test.cpp -lgmpxx -lgmp
using namespace std;

int main() {
  const mpq_class a = 1234, b{"-5678/3"};
  const auto c = a + b;
  cout << "sum is " << c << "\n";
  cout << "absolute value is " << ::abs(c) << "\n";
  return 0;
}