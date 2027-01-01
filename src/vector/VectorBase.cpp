#include "pycauset/vector/VectorBase.hpp"
#include "pycauset/core/MemoryMapper.hpp"
#include "pycauset/core/ObjectFactory.hpp"
#include <memory>

namespace pycauset {

VectorBase::VectorBase(uint64_t n) : PersistentObject(), n_(n) {}

VectorBase::VectorBase(uint64_t n, 
                       std::shared_ptr<::MemoryMapper> mapper,
                       pycauset::Structure structure,
                       pycauset::DataType data_type) 
    : PersistentObject(std::move(mapper), structure, data_type, n, 1), n_(n) {}

std::unique_ptr<PersistentObject> VectorBase::clone() const {
    auto out = ObjectFactory::clone_vector(mapper_, rows_, cols_, data_type_, structure_, seed_, scalar_);
    out->set_conjugated(is_conjugated());
    out->set_view_origin(view_origin());
    return out;
}

} // namespace pycauset
