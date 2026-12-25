#include "sparse_matrix.h"

#include <algorithm>
#include <complex>

#include "source_base/module_out/parallel_text.h"
#include "source_base/tool_quit.h"

namespace ModuleIO
{

/**
 * @brief Add value to the matrix with row and column indices
 */
template <typename T>
void SparseMatrix<T>::insert(int row, int col, T value)
{
    if (row < 0 || row >= _rows || col < 0 || col >= _cols)
    {
        ModuleBase::WARNING_QUIT("SparseMatrix::addValue", "row or col index out of range");
    }
    if (std::abs(value) > _sparse_threshold)
    {
        elements[std::make_pair(row, col)] = value;
    }
}

/**
 * @brief Print to CSR format
 */
template <typename T>
void SparseMatrix<T>::printToCSR(std::ostream& ofs, int precision)
{
    std::vector<SparseElement<T>> sorted;
    sorted.reserve(elements.size());
    for (const std::pair<const std::pair<int, int>, T>& element: elements)
    {
        sorted.push_back({element.first.first, element.first.second, element.second});
    }
    print_csr(ofs, _rows, sorted, precision);
}

template <typename T>
void print_csr(std::ostream& ofs, const int rows, const std::vector<SparseElement<T>>& elements, const int precision)
{
    ofs << " # CSR values";
    write_text(ofs, elements.size(), [&elements, precision](const std::size_t i, std::string& text) {
        text += i % 6 == 0 ? "\n " : " ";
        append_number(text, elements[i].value, precision);
    });
    ofs << "\n # CSR column indices";
    write_text(ofs, elements.size(), [&elements](const std::size_t i, std::string& text) {
        text += i % 16 == 0 ? "\n " : " ";
        text += std::to_string(elements[i].col);
    });

    std::vector<int> csr_row_ptr(rows + 1, 0);
    for (const SparseElement<T>& element: elements)
    {
        ++csr_row_ptr[element.row + 1];
    }
    for (int i = 1; i <= rows; i++)
    {
        csr_row_ptr[i] += csr_row_ptr[i - 1];
    }
    ofs << "\n # CSR row pointers";
    write_text(ofs, csr_row_ptr.size(), [&csr_row_ptr](const std::size_t i, std::string& text) {
        text += i % 16 == 0 ? "\n " : " ";
        text += std::to_string(csr_row_ptr[i]);
    });
    // Keep the completed CSR payload visible to callers without flushing each line.
    ofs << '\n' << std::endl;
}

/**
 * @brief Read CSR data from arrays
 */
template <typename T>
void SparseMatrix<T>::readCSR(const std::vector<T>& values,
                              const std::vector<int>& col_ind,
                              const std::vector<int>& row_ptr)
{
    if (row_ptr.size() != static_cast<size_t>(_rows) + 1)
    {
        ModuleBase::WARNING_QUIT("SparseMatrix::readCSR", "Invalid row_ptr size");
    }
    if (col_ind.size() != values.size())
    {
        ModuleBase::WARNING_QUIT("SparseMatrix::readCSR", "Column indices and values size mismatch");
    }

    elements.clear();
    for (int row = 0; row < _rows; row++)
    {
        for (int idx = row_ptr[row]; idx < row_ptr[row + 1]; idx++)
        {
            elements[std::make_pair(row, col_ind[idx])] = values[idx];
        }
    }
}

// define the operator to index a matrix element
template <typename T>
T SparseMatrix<T>::operator()(int row, int col) const
{
    if (row < 0 || row >= _rows || col < 0 || col >= _cols)
    {
        ModuleBase::WARNING_QUIT("SparseMatrix::operator()", "row or col index out of range");
    }
    auto it = elements.find(std::make_pair(row, col));
    if (it != elements.end())
    {
        return it->second;
    }
    else
    {
        return static_cast<T>(0);
    }
}

template void print_csr<double>(std::ostream&, int, const std::vector<SparseElement<double>>&, int);
template void print_csr<std::complex<double>>(std::ostream&,
                                              int,
                                              const std::vector<SparseElement<std::complex<double>>>&,
                                              int);

// Explicit instantiation of template classes
template class SparseMatrix<double>;
template class SparseMatrix<std::complex<double>>;

} // namespace ModuleIO
