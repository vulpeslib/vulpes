#include <iostream>
#include <mpi.h>

class S {
 public:
  static S& getInstance() {
    static S instance;  // Guaranteed to be destroyed. Instantiated on first use.
    return instance;
  }

 private:
  S() {}  // Constructor? (the {} brackets) are needed here.

 public:
  S(S const&) = delete;
  void operator=(S const&) = delete;
};

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  S& s = S::getInstance();
  for(int i = 0; i < argc; i++) {
    std::cout << argv[i] << std::endl;
  }
  std::cout << &s << std::endl;
  MPI_Finalize();
  return 0;
}