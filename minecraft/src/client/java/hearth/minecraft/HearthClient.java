package hearth.minecraft;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gui.screen.DisconnectedScreen;
import net.minecraft.client.gui.screen.TitleScreen;
import net.minecraft.client.gui.screen.multiplayer.ConnectScreen;
import net.minecraft.client.network.ServerAddress;
import net.minecraft.client.network.ServerInfo;
import net.minecraft.client.option.Perspective;
import net.minecraft.client.util.ScreenshotRecorder;
import net.minecraft.util.math.MathHelper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Base64;

/** The optional learner client exchanges rendered light, bodily signals, and relative motor drives. */
public final class HearthClient implements ClientModInitializer {
    private static final Logger LOGGER = LoggerFactory.getLogger("Hearth body");
    private static final int WIDTH = 160;
    private static final int HEIGHT = 90;

    record Effort(float yaw, float pitch, boolean forward, boolean backward, boolean left, boolean right,
                  boolean jump, boolean crouch, boolean reach, boolean touch, int ticks) {}

    private Path home;
    private int age;
    private int holding;
    private double sensation;
    private long newestCommand = -1;
    private long latestSound = -1;
    private int disconnectedTicks;

    @Override
    public void onInitializeClient() {
        if (!Boolean.getBoolean("hearth.agent")) return;
        home = FabricLoader.getInstance().getConfigDir().resolve("hearth-agent");
        try {
            Files.createDirectories(home);
        } catch (IOException failure) {
            LOGGER.error("Could not create the Hearth body exchange", failure);
            return;
        }
        ClientTickEvents.END_CLIENT_TICK.register(this::tick);
    }

    private void tick(MinecraftClient client) {
        if (client.player == null || client.world == null) {
            String server = System.getProperty("hearth.agentServer");
            if (server != null && server.startsWith("127.0.0.1:") && client.isFinishedLoading() &&
                    (client.currentScreen instanceof TitleScreen || client.currentScreen instanceof DisconnectedScreen) &&
                    ++disconnectedTicks % 100 == 0) {
                ConnectScreen.connect(new TitleScreen(), client, ServerAddress.parse(server),
                    new ServerInfo("Hearth",server,ServerInfo.ServerType.OTHER), true, null);
            }
            return;
        }
        disconnectedTicks = 0;
        client.options.hudHidden = true;
        client.options.setPerspective(Perspective.FIRST_PERSON);
        if (holding > 0 && --holding == 0) release(client);
        try {
            readEffort(client);
            float depletion = MathHelper.clamp((18.0f - client.player.getHungerManager().getFoodLevel()) / 16.0f, 0, 1);
            sensation += 0.08 * (depletion - sensation);
            if (++age % 5 == 0) expose(client);
        } catch (IOException | RuntimeException failure) {
            if (age % 100 == 0) LOGGER.warn("Hearth body exchange paused: {}", failure.getMessage());
        }
    }

    private void readEffort(MinecraftClient client) throws IOException {
        Path inbox = home.resolve("effort.json");
        if (!Files.isRegularFile(inbox)) return;
        JsonObject message = JsonParser.parseString(Files.readString(inbox)).getAsJsonObject();
        if (!message.has("sequence") || message.get("sequence").getAsLong() <= newestCommand) return;
        Effort effort = HearthMod.JSON.fromJson(message, Effort.class);
        newestCommand = message.get("sequence").getAsLong();
        var options = client.options;
        client.player.setYaw(client.player.getYaw() + MathHelper.clamp(effort.yaw(), -18, 18));
        client.player.setPitch(MathHelper.clamp(client.player.getPitch() + MathHelper.clamp(effort.pitch(), -14, 14), -80, 80));
        options.forwardKey.setPressed(effort.forward());
        options.backKey.setPressed(effort.backward());
        options.leftKey.setPressed(effort.left());
        options.rightKey.setPressed(effort.right());
        options.jumpKey.setPressed(effort.jump());
        options.sneakKey.setPressed(effort.crouch());
        options.useKey.setPressed(effort.reach());
        options.attackKey.setPressed(effort.touch());
        holding = Math.max(1, Math.min(8, effort.ticks()));
    }

    private void release(MinecraftClient client) {
        var options = client.options;
        for (var key : new net.minecraft.client.option.KeyBinding[] {
                 options.forwardKey, options.backKey, options.leftKey, options.rightKey, options.jumpKey,
                 options.sneakKey, options.useKey, options.attackKey
        }) {
            key.setPressed(false);
        }
    }

    private void expose(MinecraftClient client) throws IOException {
        JsonObject message = new JsonObject();
        message.addProperty("frame", age);
        message.addProperty("effort", newestCommand);
        var player = client.player;
        var speed = player.getVelocity();
        double relativeYaw = Math.toRadians(player.getYaw());
        message.add("body", HearthMod.JSON.toJsonTree(new double[] {
            speed.x * Math.cos(relativeYaw) + speed.z * Math.sin(relativeYaw),
            speed.y,
            -speed.x * Math.sin(relativeYaw) + speed.z * Math.cos(relativeYaw),
            player.isOnGround() ? 1 : 0,
            player.horizontalCollision ? 1 : 0,
            player.hasVehicle() ? 1 : 0,
            sensation,
        }));
        BufferedImage light = new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_INT_RGB);
        try (var image = ScreenshotRecorder.takeScreenshot(client.getFramebuffer())) {
            for (int row = 0; row < HEIGHT; row++) {
                for (int x = 0; x < WIDTH; x++) {
                    int color = image.getColor(x * image.getWidth() / WIDTH, row * image.getHeight() / HEIGHT);
                    int rgb = ((color & 255) << 16) | (color & 0xff00) | ((color >> 16) & 255);
                    light.setRGB(x, row, rgb);
                }
            }
            if (age % 10 == 0) {
                Path stage = home.resolve("view.tmp");
                image.writeTo(stage);
                Files.move(stage,home.resolve("view.png"),StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
            }
        }
        try (ByteArrayOutputStream encoded = new ByteArrayOutputStream()) {
            ImageIO.write(light, "png", encoded);
            message.addProperty("light", Base64.getEncoder().encodeToString(encoded.toByteArray()));
        }
        Path audioPath = home.resolve("sound.json");
        if (Files.isRegularFile(audioPath)) {
            JsonObject audio = JsonParser.parseString(Files.readString(audioPath)).getAsJsonObject();
            long sequence = audio.get("sequence").getAsLong();
            if (sequence != latestSound) {
                latestSound = sequence;
                message.addProperty("sound", audio.get("wave").getAsString());
            }
        }
        Path stage = home.resolve("sense.tmp");
        Files.writeString(stage, HearthMod.JSON.toJson(message));
        Files.move(stage, home.resolve("sense.json"), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    }
}
