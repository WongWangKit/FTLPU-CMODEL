#pragma once

#include "ftlpu/core/bf16.hpp"
#include "ftlpu/vxm/native_datapath.hpp"
#include "ftlpu/vxm/topk_instruction.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace ftlpu {

// Scalar VXM control port for route weights. It uses the regular VXM LUT
// contents and its registered lookup stages. At most one request is in flight.
class VxmRouteWeightArithmetic {
public:
    void begin_softmax(std::uint32_t max_bits)
    {
        require_idle();
        maximum_ = std::bit_cast<float>(max_bits);
        if (!std::isfinite(maximum_))
            throw std::invalid_argument("selected softmax requires finite logits");
        sum_ = 0;
    }

    void selected_exp(std::uint32_t bits, unsigned slot)
    {
        submit(0, arithmetic(rtl::VxmOperation::Subtract, std::bit_cast<float>(bits), maximum_),
               {Operation::SelectedExp, slot});
    }

    void selected_reciprocal()
    {
        submit(1, sum_, {Operation::SelectedInverse, 0});
    }

    std::uint32_t selected_weight(unsigned slot) const
    {
        return weight_bits(arithmetic(rtl::VxmOperation::Multiply, values_.at(slot), inverse_));
    }

    void shared_exp(std::uint32_t bits)
    {
        const auto logit = Bf16::from_float(std::bit_cast<float>(bits)).to_float();
        submit(0, -logit, {Operation::SharedExp, 0});
    }

    void shared_reciprocal()
    {
        submit(1, arithmetic(rtl::VxmOperation::Add, 1.0f, shared_), {Operation::SharedInverse, 0});
    }

    std::uint32_t shared_weight() const { return weight_bits(shared_); }
    bool idle() const { return !request_ && !inflight_ && !ready_; }

    bool take_ready()
    {
        const bool ready = ready_;
        ready_ = false;
        return ready;
    }

    void tick(const rtl::LaneLuts& luts)
    {
        const auto result = alu_.tick(request_, luts);
        request_.reset();
        if (!result) return;
        if (result->fault) throw std::logic_error("native VXM routing LUT fault");
        const auto [op, slot] = tag_;
        const auto value = std::bit_cast<float>(result->bits);
        switch (op) {
        case Operation::SelectedExp:
            values_.at(slot) = value;
            sum_ = arithmetic(rtl::VxmOperation::Add, sum_, value); break;
        case Operation::SelectedInverse: inverse_ = value; break;
        case Operation::SharedExp:
        case Operation::SharedInverse: shared_ = value; break;
        }
        inflight_ = false; ready_ = true;
    }

private:
    enum class Operation { SelectedExp, SelectedInverse, SharedExp, SharedInverse };
    struct Tag { Operation op{}; unsigned slot{}; };


    void require_idle() const
    {
        if (!idle())
            throw std::logic_error("VXM route weight lookup still in flight");
    }

    static float arithmetic(rtl::VxmOperation op, float a, float b) {
        return std::bit_cast<float>(rtl::vxmath::basic(op, rtl::Format::Fp32,
            std::bit_cast<std::uint32_t>(a), std::bit_cast<std::uint32_t>(b)));
    }
    void submit(unsigned function, float value, Tag tag)
    {
        require_idle();
        alu_ = rtl::VxmAlu(function == 0 ? 1 : 3);
        request_ = rtl::VxmAlu::Request{rtl::VxmOperation::Special0, rtl::Format::Fp32,
            std::bit_cast<std::uint32_t>(value), 0, 0};
        tag_ = tag; inflight_ = true;
    }

    static std::uint32_t weight_bits(float value)
    {
        return std::bit_cast<std::uint32_t>(Bf16::from_float(value).to_float());
    }

    rtl::VxmAlu alu_{1};
    std::optional<rtl::VxmAlu::Request> request_;
    Tag tag_{};
    bool inflight_{};
    std::array<float, VxmTopKInstruction::max_k> values_{};
    float maximum_{}, sum_{}, inverse_{}, shared_{};
    bool ready_{};
};
} // namespace ftlpu
