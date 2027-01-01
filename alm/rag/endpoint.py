"""Guard for the optional language-model endpoint: a public app must not reach private hosts.

The typed address is checked before use, and every address is checked again at the moment of
connecting, so a name cannot answer with a public address for the check and a private one for the
request (DNS rebinding). Redirects are not followed and environment proxies are not used.
"""

import http.client
import ipaddress
import re
import socket
import sys
from collections.abc import Callable
from typing import Any
from urllib import parse as urllib_parse
from urllib import request as urllib_request

_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
# Azure's host service has a public-looking address but only answers inside a virtual machine.
_CLOUD_SERVICE_ADDRESSES = frozenset({ipaddress.ip_address("168.63.129.16")})
_NAT64 = ipaddress.ip_network("64:ff9b::/96")  # carries an IPv4 address in its last 32 bits
_NETLOC = re.compile(r"[a-z0-9._\-\[\]:]+", re.IGNORECASE)  # no user name, "%" or backslash
_HOSTNAME = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)+")  # at least two labels
_NUMERIC_LABEL = re.compile(r"0x[0-9a-f]*|\d+")


class EndpointRefused(OSError):
    """The host is one the app must not contact."""


def is_public_address(address: str) -> bool:
    """True only for a globally routable unicast address, including one wrapped in IPv6."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip in _NAT64:
            ip = ipaddress.IPv4Address(int(ip) & 0xFFFF_FFFF)
        elif ip.is_site_local:
            return False
    return (
        ip.is_global
        and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified)
        and ip not in _CLOUD_SERVICE_ADDRESSES
    )


def resolve_host(host: str, port: int) -> list[str]:
    """Every A and AAAA address of a host (separate so that tests can stand in for DNS)."""
    return [info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


def public_addresses(host: str, port: int) -> list[str]:
    """Resolve a host and refuse it unless every address it resolves to is public."""
    try:
        addresses = resolve_host(host, port)
    except (OSError, UnicodeError) as exc:
        raise EndpointRefused("the host name could not be resolved") from exc
    if not addresses or not all(is_public_address(a) for a in addresses):
        raise EndpointRefused("private network addresses are not allowed")
    return addresses


def api_base_problem(api_base: str) -> str | None:
    """Why an endpoint is refused, or None if it is https with only public addresses behind it."""
    if sys.platform == "emscripten":  # the in-browser build has no real name resolution
        return "language-model mode is not available in the in-browser demo"
    url = api_base.strip()
    if any(not "!" <= char <= "~" for char in url):  # printable ASCII without spaces
        return "the API base URL contains spaces or unusual characters"
    try:
        parts = urllib_parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return "the API base URL is not a valid address"
    host = (parts.hostname or "").rstrip(".")
    if parts.scheme != "https" or not host:
        return "the API base URL must start with https://"
    if "?" in url or "#" in url:
        return "the API base URL must not contain a query or fragment"
    if not _NETLOC.fullmatch(parts.netloc):
        return "only a host name and port are allowed before the path"
    if host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        return "local and internal hosts are not allowed"
    if ":" not in host:  # a name or an IPv4 address; IPv6 literals contain colons
        if _NUMERIC_LABEL.fullmatch(host.rsplit(".", 1)[-1]):
            # Forms such as 127.1 or 0x7f.0.0.1 are read as addresses by some resolvers.
            try:
                ipaddress.IPv4Address(host)
            except ValueError:
                return "IP addresses must be written in standard dotted form"
        elif not _HOSTNAME.fullmatch(host):
            return "local and internal hosts are not allowed"
    try:
        public_addresses(host, port or 443)
    except EndpointRefused as exc:
        return str(exc)
    return None


def _connect_to_public(
    address: tuple[str, int], timeout: Any = None, source_address: Any = None
) -> socket.socket:
    """socket.create_connection that only connects to addresses checked just now."""
    host, port = address
    failure: OSError = EndpointRefused("the host has no usable address")
    for checked in public_addresses(host, port):
        try:
            return socket.create_connection((checked, port), timeout, source_address)
        except OSError as exc:
            failure = exc
    raise failure


def _guarded(connection_class: type) -> Callable[..., Any]:
    """A connection factory for urllib whose sockets go through _connect_to_public.

    Only the socket is replaced: TLS still verifies the certificate against the host name.
    """

    def build(host: str, **kwargs: Any) -> Any:
        connection = connection_class(host, **kwargs)
        connection._create_connection = _connect_to_public
        return connection

    return build


class _PublicHandler(urllib_request.AbstractHTTPHandler):
    """HTTP and HTTPS through guarded connections.

    HTTPSConnection is looked up only when used: a Python without ssl does not have it.
    """

    def http_open(self, req: urllib_request.Request) -> Any:
        return self.do_open(_guarded(http.client.HTTPConnection), req)

    def https_open(self, req: urllib_request.Request) -> Any:
        return self.do_open(_guarded(http.client.HTTPSConnection), req)

    http_request = https_request = urllib_request.AbstractHTTPHandler.do_request_


class _NoRedirect(urllib_request.HTTPRedirectHandler):
    """Refuse redirects: a checked endpoint must not forward the call elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


def open_public(req: urllib_request.Request, timeout: float) -> Any:
    """Open a request to public addresses only, with no redirects and no proxy."""
    opener = urllib_request.OpenerDirector()
    for handler in (
        urllib_request.UnknownHandler(),
        _PublicHandler(),
        _NoRedirect(),
        urllib_request.HTTPDefaultErrorHandler(),
        urllib_request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener.open(req, timeout=timeout)
