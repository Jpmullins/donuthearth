package hearth.minecraft;

import net.minecraft.network.RegistryByteBuf;
import net.minecraft.network.codec.PacketCodec;
import net.minecraft.network.packet.CustomPayload;
import net.minecraft.util.Identifier;

/** A brief sensation from a nearby resident's reassuring touch. */
public record ComfortPulse() implements CustomPayload {
    public static final Id<ComfortPulse> ID = new Id<>(Identifier.of("hearth", "comfort_touch"));
    public static final PacketCodec<RegistryByteBuf, ComfortPulse> CODEC = PacketCodec.unit(new ComfortPulse());

    @Override
    public Id<? extends CustomPayload> getId() {
        return ID;
    }
}
