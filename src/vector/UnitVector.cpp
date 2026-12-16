#include "pycauset/vector/UnitVector.hpp"

#include "pycauset/core/DTypeDispatch.hpp"

namespace pycauset {

// 1 in the vector's dtype under the view: the same rule as a stored element (a float32 vector
// scaled by 0.1 reads float32(0.1), a complex one scaled by inf reads NumPy's complex product).
std::complex<double> UnitVector::active_value() const {
    return visit_dtype(data_type_, [&](auto tag) {
        using T = typename decltype(tag)::type;
        return view_value(T(1), scalar_, is_conjugated());
    });
}

}  // namespace pycauset
