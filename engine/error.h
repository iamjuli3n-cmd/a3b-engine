#pragma once

#include <format>
#include <stdexcept>
#include <string>

namespace a3b {

// Toute erreur prévue du moteur : fichier absent, abîmé ou incompatible. Le message est destiné à l'utilisateur.
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class... Args>
[[noreturn]] void fail(std::format_string<Args...> message, Args&&... args) {
    throw Error(std::format(message, std::forward<Args>(args)...));
}

}  // namespace a3b
