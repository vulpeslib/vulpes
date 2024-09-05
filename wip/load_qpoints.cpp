#include <gmpxx.h>

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace std;

// Function to split a line into words based on spaces
vector<string> split(const string& line) {
  vector<string> words;
  stringstream ss(line);
  string word;

  while (ss >> word) {
    words.push_back(word);
  }

  return words;
}

int main() {
  string path = "../vulpes/quadrature/original_weights/tet/";

  vector<string> files;

  // Iterate over the directory and add the file names to the vector
  for (const auto& entry : fs::directory_iterator(path)) {
    if (entry.is_regular_file()) {  // Ensure that it is a regular file
      files.push_back(entry.path().filename().string());
    }
  }

  // Sort the file names alphabetically
  sort(files.begin(), files.end());

  int degree = 1;
  for (const auto& filename : files) {
    ifstream file(path + filename);
    if (!file.is_open()) {
      cerr << "Error: Could not open the file!" << endl;
      return 1;
    }

    vector<vector<string>> lines;
    string line;

    // Reading the file line by line
    while (getline(file, line)) {
      vector<string> words = split(line);  // Split the line into words
      lines.push_back(words);  // Add the list of words to the vector of vectors
    }

    file.close();

    mpf_set_default_prec(512);
    vector<vector<mpf_class>> qpoints;

    // Output the results
    for (const auto& line : lines) {
      qpoints.emplace_back();
      for (const auto& word : line) qpoints.back().emplace_back(word);
    }

    std::cout << std::scientific << std::setprecision(20);
    std::cout << "// Jaskowiec and Sukumar, degree " << degree << std::endl;
    std::cout << "{\n{" << std::endl;
    for (const auto& qpoint : qpoints) {
      assert(qpoint.size() == 4);
      std::cout << "{{";
      std::cout << qpoint[0] * 2 - 1 << ",";
      std::cout << qpoint[1] * 2 - 1 << ",";
      std::cout << qpoint[2] * 2 - 1 << "},";
      std::cout << qpoint[3] * mpq_class(4, 3) << "},";
      std::cout << std::endl;
    }
    std::cout << "}," << std::endl;
    std::cout << degree++ << "\n}," << std::endl;
  }
  return 0;
}
